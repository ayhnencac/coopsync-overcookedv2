"""Cross-view RGB communication: independently rendered candidate appearances."""
import argparse, json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

COLORS=torch.tensor([[.8,.2,.2],[.2,.8,.2],[.2,.2,.8],[.8,.8,.2]])

def episodes(n,seed,device,noise):
    g=torch.Generator(device=device).manual_seed(seed)
    order=torch.rand(n,4,device=device,generator=g).argsort(1)
    # Latent 4x4 motifs are spatially correlated but have balanced color means.
    latent=(torch.rand(n,4,1,4,4,device=device,generator=g)>.5).float()*2-1
    foil=(torch.rand(n,4,1,4,4,device=device,generator=g)>.5).float()*2-1
    latent=F.interpolate(latent.flatten(0,1),size=8,mode='nearest').view(n,4,1,8,8)
    foil=F.interpolate(foil.flatten(0,1),size=8,mode='nearest').view(n,4,1,8,8)
    base=COLORS.to(device)[order][...,None,None]
    source=(base + .15*latent).clamp(0,1)
    # Independently chosen exposure and texture; no candidate pixel is copied.
    target=torch.randint(2,(n,),device=device,generator=g)
    loc_pos=torch.randint(4,(n,),device=device,generator=g)
    loc=order[torch.arange(n,device=device),loc_pos]
    idx=torch.arange(n,device=device)
    candidates=[]
    for k in range(2):
        pattern=latent.clone()
        mismatch=(target!=k)
        pattern[idx[mismatch],loc_pos[mismatch]]=foil[idx[mismatch],loc_pos[mismatch]]
        exposure=.55+.5*torch.rand(n,4,1,1,1,device=device,generator=g)
        offset=(torch.rand(n,4,1,1,1,device=device,generator=g)-.5)*.12
        rendered=(base*exposure+offset+.15*pattern).clamp(0,1)
        rendered=(rendered+noise*torch.randn(rendered.shape,device=device,generator=g)).clamp(0,1)
        candidates.append(rendered)
    return source,torch.stack(candidates,1),target,loc,loc_pos

def request(source,tray):
    # Receiver points to the tile about which its two candidate views disagree most.
    a=tray[:,0].mean(2,keepdim=True);b=tray[:,1].mean(2,keepdim=True)
    a=a-a.mean((-1,-2),keepdim=True);b=b-b.mean((-1,-2),keepdim=True)
    diff=(a-b).square().mean((-1,-2,-3))
    loc=diff.argmax(1)
    return COLORS.to(source.device).sub(source.mean((-1,-2))[torch.arange(len(loc),device=loc.device),loc,None]).square().sum(-1).argmin(1)

def scores(source,tray):
    # Structural match after eliminating exposure and per-tile color offsets.
    s=source.mean(2,keepdim=True);t=tray.mean(3,keepdim=True)
    s=s-s.mean((-1,-2),keepdim=True);t=t-t.mean((-1,-2),keepdim=True)
    s=s/(s.square().mean((-1,-2),keepdim=True).sqrt()+.03)
    t=t/(t.square().mean((-1,-2),keepdim=True).sqrt()+.03)
    return -(s[:,None]-t).square().mean((-1,-2,-3)).transpose(1,2)

class Sender(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.GELU(),nn.Conv2d(16,32,3,padding=1),nn.GELU(),nn.Flatten(),nn.Linear(32*8*8,64),nn.GELU())
        self.shared=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,64),nn.GELU(),nn.Linear(64,64))
        self.word=nn.Embedding(5,64)
        self.film=nn.Linear(64,128)
        self.head=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x,request,mode):
        h=self.encoder(x.flatten(0,1)).view(len(x),4,64)
        h=h+self.shared(h)
        if mode=='self': request=torch.full_like(request,4)
        w=self.word(request)[:,None].expand_as(h)
        scale,shift=self.film(w).chunk(2,-1)
        if mode=='loop': h=h+self.shared(h*(1+scale)+shift)
        else: h=h+self.shared(h);w=w*(1+scale)+shift
        return self.head(torch.cat([h,w],-1)).squeeze(-1)

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in args.seeds:
        for mode in ['self','head','loop']:
            torch.manual_seed(seed);m=Sender().to(args.device);opt=torch.optim.AdamW(m.parameters(),lr=.001)
            for step in range(args.steps):
                x,tray,y,loc,loc_pos=episodes(64,seed*100000+step,args.device,args.train_noise)
                q=request(x,tray);r=scores(x,tray).mul(8).softmax(-1).gather(-1,y[:,None,None].expand(-1,4,1)).squeeze(-1)
                loss=-(m(x,q,mode).softmax(-1)*r.detach()).sum(-1).mean()
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for noise in args.test_noise:
                    x,tray,y,loc,loc_pos=episodes(1024,args.test_seed,args.device,noise)
                    q=request(x,tray);sc=scores(x,tray)
                    for swap in [False,True]:
                        cue=q.roll(1) if swap else q
                        sel=m(x,cue,mode).argmax(1)
                        prediction=sc[torch.arange(len(x),device=args.device),sel].argmax(-1)
                        rows.append(dict(seed=seed,mode=mode,noise=noise,swapped=swap,accuracy=(prediction==y).float().mean().item(),request_accuracy=(q==loc).float().mean().item(),selector_accuracy=(sel==loc_pos).float().mean().item()))
            torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
            (out/'results.json').write_text(json.dumps(dict(config=vars(args),rows=rows),indent=2))
            print(rows[-2],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--steps',type=int,default=200);p.add_argument('--train-noise',type=float,default=.15);p.add_argument('--test-noise',type=float,nargs='+',default=[.15,.25]);p.add_argument('--test-seed',type=int,default=929110);run(p.parse_args())
