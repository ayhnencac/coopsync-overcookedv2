"""Train sender with a partner-provided RGB glyph and mark coordinate."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from visual_query_64 import episodes,invariant_check
from visual_query_eval import focused_scores,oracle_accuracy

class VisualQuerySender(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        self.conv1=nn.Sequential(nn.Conv2d(5,24,3,padding=1),nn.GELU())
        self.conv2=nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.GELU(),
                                 nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(96,width),nn.GELU())
        self.index=nn.Embedding(65,24)
        self.glyph=nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.GELU(),
                                 nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(48,24))
        self.film=nn.Linear(24,48)
        self.head=nn.Sequential(nn.Linear(width+24,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,x,q,clue,mode):
        n=len(x);side=x.shape[-1]
        coord=torch.linspace(-1,1,side,device=x.device)
        yy,xx=torch.meshgrid(coord,coord,indexing='ij')
        spatial=torch.stack([yy,xx])[None,None].expand(n,4,-1,-1,-1)
        z=self.conv1(torch.cat([x,spatial],2).flatten(0,1))
        w=self.index(q)+self.glyph(clue)
        if mode=='self':w=self.index(torch.full_like(q,64))
        w=w[:,None].expand(n,4,24).reshape(n*4,24)
        scale,shift=self.film(w).chunk(2,-1)
        if mode=='early':z=z*(1+scale[:,:,None,None])+shift[:,:,None,None]
        h=self.conv2(z)
        if mode=='late':w=w*(1+scale)+shift
        return self.head(torch.cat([h,w],-1)).view(n,4)

def evaluate(m,mode,x,tray,q,clue,loc,target):
    idx=torch.arange(len(x),device=x.device)
    first=m(x,q[:,0],clue[:,0],mode).argmax(-1)
    s1=focused_scores(x,tray,q[:,0])[idx,first]
    group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
    branch=1+group
    q2=q[idx,branch];c2=clue[idx,branch]
    second=m(x,q2,c2,mode).argmax(-1)
    s2=focused_scores(x,tray,q2)[idx,second]
    return dict(accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),
                first_locator=(first==loc[:,0]).float().mean().item(),
                second_locator=(second==loc[idx,branch]).float().mean().item(),
                oracle=oracle_accuracy(x,tray,q,loc,target))

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    invariant_check(1024,7,a.device)
    rows=[]
    for seed in a.seeds:
      for mode in ('self','late','early'):
        torch.manual_seed(seed);m=VisualQuerySender(a.width).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,clue,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,with_candidates=False)
            turn=(torch.arange(a.batch,device=a.device)+step)%3
            cue=q.gather(1,turn[:,None]).squeeze(1)
            glyph=clue[torch.arange(a.batch,device=a.device),turn]
            goal=loc.gather(1,turn[:,None]).squeeze(1)
            loss=F.cross_entropy(m(x,cue,glyph,mode),goal)
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
          for test_seed in a.test_seeds:
           for noise in a.test_noises:
            x,tray,q,clue,loc,target,_=episodes(a.test_n,test_seed,a.device,noise)
            rows.append(dict(train_seed=seed,mode=mode,test_seed=test_seed,noise=noise,
                             parameters=sum(p.numel() for p in m.parameters()),
                             **evaluate(m,mode,x,tray,q,clue,loc,target)))
        torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print(rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[91,92,93]);p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--width',type=int,default=16)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[1412731,1412732,1412733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08]);p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
