"""Harder adaptive game: 64 queried RGB marks at 16x16 resolution."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from experiment_query import PALETTE
from evaluate_two_round import receiver_scores

class Sender64(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        self.conv1=nn.Sequential(nn.Conv2d(5,24,3,padding=1),nn.GELU())
        self.conv2=nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(96,width),nn.GELU())
        self.word=nn.Embedding(65,24);self.film=nn.Linear(24,48)
        self.head=nn.Sequential(nn.Linear(width+24,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,x,query,mode):
        n=len(x);coord=torch.linspace(-1,1,x.shape[-1],device=x.device)
        yy,xx=torch.meshgrid(coord,coord,indexing='ij')
        spatial=torch.stack([yy,xx])[None,None].expand(n,4,-1,-1,-1)
        z=self.conv1(torch.cat([x,spatial],2).flatten(0,1))
        q=query if mode!='self' else torch.full_like(query,64)
        w=self.word(q)[:,None].expand(n,4,24).reshape(-1,24)
        scale,shift=self.film(w).chunk(2,-1)
        if mode=='loop':z=z*(1+scale[:,:,None,None])+shift[:,:,None,None]
        h=self.conv2(z)
        if mode=='head':w=w*(1+scale)+shift
        return self.head(torch.cat([h,w],-1)).view(n,4)

def episodes(n,seed,device,noise):
    g=torch.Generator(device=device).manual_seed(seed);idx=torch.arange(n,device=device)
    q=torch.rand(n,64,device=device,generator=g).argsort(1)[:,:3]
    loc=torch.rand(n,4,device=device,generator=g).argsort(1)[:,:3]
    bits=torch.randint(2,(n,4,64),device=device,generator=g).float()
    for j in range(3):bits[idx,:,q[:,j]]=0;bits[idx,loc[:,j],q[:,j]]=1
    base=PALETTE.to(device)[torch.rand(n,4,device=device,generator=g).argsort(1)]
    def render(b,jitter):
        grid=F.interpolate(b.view(n*4,1,8,8),size=(16,16),mode='nearest').view(n,4,1,16,16)
        exposure=1+torch.randn(n,4,1,1,1,device=device,generator=g)*jitter
        x=base[...,None,None]*exposure+.18*(2*grid-1)
        return (x+noise*torch.randn(x.shape,device=device,generator=g)).clamp(0,1)
    source=render(bits,0);target=torch.randint(4,(n,),device=device,generator=g);tray=[]
    for k in range(4):
        b=bits.clone();different_group=((target//2)!=(k//2))
        b[idx[different_group],loc[different_group,0],q[different_group,0]]=0
        branch=1 if k<2 else 2
        flip=(k%2)!=(target%2)
        b[idx[flip],loc[flip,branch],q[flip,branch]]=0
        tray.append(render(b,.2))
    return source,torch.stack(tray,1),q,loc,target

def evaluate(m,mode,x,tray,q,loc,target):
    sc=receiver_scores(x,tray);idx=torch.arange(len(x),device=x.device)
    first=m(x,q[:,0],mode).argmax(-1);s1=sc[idx,first]
    group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
    second=m(x,q[idx,1+group],mode).argmax(-1)
    return dict(accuracy=((s1+sc[idx,second]).argmax(-1)==target).float().mean().item(),group_accuracy=(group==target//2).float().mean().item(),first_locator=(first==loc[:,0]).float().mean().item(),second_locator=(second==loc[idx,1+group]).float().mean().item())

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        for mode in ['self','head','loop']:
            torch.manual_seed(seed);m=Sender64(a.width).to(a.device);opt=torch.optim.AdamW(m.parameters(),lr=.002)
            for step in range(a.steps):
                x,tray,q,loc,y=episodes(a.batch,seed*100000+step,a.device,a.noise)
                turn=(torch.arange(len(x),device=a.device)+step)%3
                cue=q.gather(1,turn[:,None]).squeeze(1);goal=loc.gather(1,turn[:,None]).squeeze(1)
                loss=F.cross_entropy(m(x,cue,mode),goal)
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for test_seed in a.test_seeds:
                    x,tray,q,loc,y=episodes(a.test_n,test_seed,a.device,a.noise)
                    rows.append(dict(seed=seed,mode=mode,width=a.width,test_seed=test_seed,parameters=sum(p.numel() for p in m.parameters()),**evaluate(m,mode,x,tray,q,loc,y)))
            torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
            (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2));print(rows[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--steps',type=int,default=6000);p.add_argument('--width',type=int,default=16);p.add_argument('--batch',type=int,default=64);p.add_argument('--noise',type=float,default=.1);p.add_argument('--test-seeds',type=int,nargs='+',default=[91231,91232,91233]);p.add_argument('--test-n',type=int,default=2048);run(p.parse_args())
