"""Query-conditioned visual search and image reply in a two-agent protocol."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

PALETTE=torch.tensor([[.75,.25,.25],[.25,.75,.25],[.25,.25,.75],[.75,.75,.25]])

def episodes(n,seed,device,noise):
    g=torch.Generator(device=device).manual_seed(seed)
    query=torch.randint(16,(n,),device=device,generator=g)
    loc=torch.randint(4,(n,),device=device,generator=g)
    bits=torch.randint(2,(n,4,16),device=device,generator=g).float()
    idx=torch.arange(n,device=device)
    bits[idx,:,query]=0
    bits[idx,loc,query]=1
    order=torch.rand(n,4,device=device,generator=g).argsort(1)
    base=PALETTE.to(device)[order]
    def render(mask,jitter):
        grid=F.interpolate(mask.view(n*4,1,4,4),size=(8,8),mode='nearest').view(n,4,1,8,8)
        exposure=1+torch.randn(n,4,1,1,1,device=device,generator=g)*jitter
        out=base[...,None,None]*exposure + .18*(2*grid-1)
        out=out+torch.randn(out.shape,device=device,generator=g)*noise
        return out.clamp(0,1)
    source=render(bits,0)
    target=torch.randint(2,(n,),device=device,generator=g)
    tray=[]
    for k in range(2):
        b=bits.clone()
        wrong=(target!=k)
        b[idx[wrong],loc[wrong],query[wrong]]=0
        tray.append(render(b,.2))
    return source,torch.stack(tray,1),query,loc,target

def receiver_scores(source,tray):
    # B locates the returned crop by its coarse color, then compares structure.
    # Use aligned tile index: layouts are shared; exposure is independent.
    a=source.mean(2,keepdim=True);b=tray.mean(3,keepdim=True)
    a=a-a.mean((-1,-2),keepdim=True);b=b-b.mean((-1,-2),keepdim=True)
    return -(a[:,None]-b).square().mean((-1,-2,-3)).transpose(1,2)

class Sender(nn.Module):
    def __init__(self,width=8):
        super().__init__()
        self.conv1=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.GELU())
        self.conv2=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(64,width),nn.GELU())
        self.word=nn.Embedding(17,16)
        self.film=nn.Linear(16,32)
        self.head=nn.Sequential(nn.Linear(width+16,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,x,query,mode):
        z=self.conv1(x.flatten(0,1))
        q=query if mode!='self' else torch.full_like(query,16)
        w=self.word(q)[:,None].expand(len(x),4,16).reshape(-1,16)
        scale,shift=self.film(w).chunk(2,-1)
        if mode=='loop': z=z*(1+scale[:,:,None,None])+shift[:,:,None,None]
        h=self.conv2(z)
        if mode=='head': w=w*(1+scale)+shift
        return self.head(torch.cat([h,w],-1)).view(len(x),4)

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in args.seeds:
        for mode in ['self','head','loop']:
            torch.manual_seed(seed);model=Sender(args.width).to(args.device);opt=torch.optim.AdamW(model.parameters(),lr=.002)
            for step in range(args.steps):
                x,tray,q,loc,y=episodes(96,seed*100000+step,args.device,args.noise)
                loss=F.cross_entropy(model(x,q,mode),loc)
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for noise in args.test_noise:
                    x,tray,q,loc,y=episodes(2048,args.test_seed,args.device,noise)
                    for swap in [False,True]:
                        cue=q.roll(1) if swap else q
                        selected=model(x,cue,mode).argmax(-1)
                        sc=receiver_scores(x,tray)
                        choice=sc[torch.arange(len(x),device=args.device),selected].argmax(-1)
                        rows.append(dict(seed=seed,mode=mode,noise=noise,swapped=swap,selector_accuracy=(selected==loc).float().mean().item(),task_accuracy=(choice==y).float().mean().item()))
            torch.save(model.state_dict(),out/f'{seed}-{mode}.pt')
            (out/'results.json').write_text(json.dumps(dict(config=vars(args),rows=rows),indent=2))
            print(rows[-2],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--steps',type=int,default=1000);p.add_argument('--width',type=int,default=8);p.add_argument('--noise',type=float,default=.04);p.add_argument('--test-noise',type=float,nargs='+',default=[.04,.1]);p.add_argument('--test-seed',type=int,default=929110);run(p.parse_args())
