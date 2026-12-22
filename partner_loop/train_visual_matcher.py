"""Strong late spatial-token matcher for RGB glyph requests."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from visual_query_64 import episodes
from visual_query_eval import focused_scores,oracle_accuracy

class VisualTemplateMatcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(24,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x,q,clue):
        n=len(x);idx=torch.arange(n,device=x.device)
        tokens=x.reshape(n,4,3,8,2,8,2).permute(0,1,3,5,2,4,6).reshape(n,4,64,3,4)
        patch=tokens[idx,:,q]
        patch=((patch-x.mean((-1,-2))[...,None])/.18).reshape(n,4,12)
        query=((F.avg_pool2d(clue,4)-.5)/.3).reshape(n,12)
        return self.net(torch.cat([patch,query[:,None].expand(-1,4,-1)],-1)).squeeze(-1)

def evaluate(m,x,tray,q,clue,loc,target,shuffle=False):
    n=len(x);idx=torch.arange(n,device=x.device)
    c1=clue[:,0].roll(1,0) if shuffle else clue[:,0]
    first=m(x,q[:,0],c1).argmax(-1)
    s1=focused_scores(x,tray,q[:,0])[idx,first]
    group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
    branch=1+group;q2=q[idx,branch];c2=clue[idx,branch]
    if shuffle:c2=c2.roll(1,0)
    second=m(x,q2,c2).argmax(-1)
    s2=focused_scores(x,tray,q2)[idx,second]
    return dict(accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),
                first_locator=(first==loc[:,0]).float().mean().item(),
                second_locator=(second==loc[idx,branch]).float().mean().item())

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        torch.manual_seed(seed);m=VisualTemplateMatcher().to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,clue,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,with_candidates=False,
                                         template_ids=a.train_templates)
            turn=(torch.arange(a.batch,device=a.device)+step)%3
            cue=q.gather(1,turn[:,None]).squeeze(1)
            glyph=clue[torch.arange(a.batch,device=a.device),turn]
            goal=loc.gather(1,turn[:,None]).squeeze(1)
            loss=F.cross_entropy(m(x,cue,glyph),goal)
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
          for test_seed in a.test_seeds:
           for noise in a.test_noises:
            x,tray,q,clue,loc,target,_=episodes(a.test_n,test_seed,a.device,noise,
                                                 template_ids=a.test_templates)
            for shuffled in (False,True):
                rows.append(dict(train_seed=seed,test_seed=test_seed,noise=noise,shuffled_clue=shuffled,
                                 oracle=oracle_accuracy(x,tray,q,loc,target),
                                 parameters=sum(p.numel() for p in m.parameters()),
                                 **evaluate(m,x,tray,q,clue,loc,target,shuffled)))
        torch.save(m.state_dict(),out/f'{seed}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print(rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[101,102,103]);p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[1512731,1512732,1512733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08]);p.add_argument('--test-n',type=int,default=1024)
    p.add_argument('--train-templates',type=int,nargs='+');p.add_argument('--test-templates',type=int,nargs='+')
    run(p.parse_args())
