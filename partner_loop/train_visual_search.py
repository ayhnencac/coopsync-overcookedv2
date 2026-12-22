"""Query-before-pooling versus query-after-pooling for RGB-only requests."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from visual_search_16 import episodes,invariant_check
from visual_search_eval import infer_position,score_reply,oracle_accuracy,tokens

class VisualSearchSender(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.patch=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.clue=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.match=nn.Sequential(nn.Linear(width*4,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x,clue,mode):
        n=len(x)
        raw=tokens(x)
        raw=((raw-x.mean((-1,-2))[:,:,None,:,None])/.18).reshape(n,4,16,48)
        glyph=((F.avg_pool2d(clue,4)-.5)/.3).reshape(n,48)
        p=self.patch(raw);c=self.clue(glyph)[:,None,None].expand(-1,4,16,-1)
        if mode=='late':
            p=p.mean(2,keepdim=True);c=c[:,:,:1]
        feature=torch.cat((p,c,(p-c).abs(),p*c),-1)
        score=self.match(feature).squeeze(-1)
        return score.logsumexp(-1) if mode=='early' else score.squeeze(-1)

def evaluate(m,mode,x,tray,clue,positions,loc,target,shuffled=False):
    n=len(x);idx=torch.arange(n,device=x.device)
    c1=clue[:,0].roll(1,0) if shuffled else clue[:,0]
    first=m(x,c1,mode).argmax(-1)
    p0=infer_position(tray,clue[:,0]);s1=score_reply(x[idx,first],tray[idx,:,first],p0)
    group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
    node=1+group;c2=clue[idx,node]
    second=m(x,c2.roll(1,0) if shuffled else c2,mode).argmax(-1)
    p1=infer_position(tray,c2);s2=score_reply(x[idx,second],tray[idx,:,second],p1)
    return dict(accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),
                first_locator=(first==loc[:,0]).float().mean().item(),
                second_locator=(second==loc[idx,node]).float().mean().item(),
                oracle=oracle_accuracy(x,tray,clue,loc,target,positions)['accuracy'])

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    invariant_check(1024,7,a.device);rows=[]
    for seed in a.seeds:
      for mode in ('late','early'):
        torch.manual_seed(seed);m=VisualSearchSender(a.width).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,clue,_,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,with_candidates=False)
            turn=(torch.arange(a.batch,device=a.device)+step)%3
            glyph=clue[torch.arange(a.batch,device=a.device),turn]
            goal=loc.gather(1,turn[:,None]).squeeze(1)
            loss=F.cross_entropy(m(x,glyph,mode),goal)
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
          for test_seed in a.test_seeds:
           for noise in a.test_noises:
            x,tray,clue,positions,loc,target,_=episodes(a.test_n,test_seed,a.device,noise)
            for shuffled in (False,True):
                rows.append(dict(train_seed=seed,mode=mode,test_seed=test_seed,noise=noise,shuffled_clue=shuffled,
                                 parameters=sum(p.numel() for p in m.parameters()),
                                 **evaluate(m,mode,x,tray,clue,positions,loc,target,shuffled)))
        torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print(rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[121,122,123]);p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[2112731,2112732,2112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08]);p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
