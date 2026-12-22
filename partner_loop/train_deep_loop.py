"""AdaLoop-inspired deep supervision and offline answer-stability stopping."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from train_recurrent_64 import RecurrentSender64
from symmetric_64 import episodes
from analyze_64_focus import focused_scores

class DeepLoopSender(RecurrentSender64):
    def __init__(self,width=16,depth=3):super().__init__(width,depth)
    def forward_depths(self,x,query,mode):
        n=len(x);coord=torch.linspace(-1,1,x.shape[-1],device=x.device)
        yy,xx=torch.meshgrid(coord,coord,indexing='ij')
        spatial=torch.stack([yy,xx])[None,None].expand(n,4,-1,-1,-1)
        z=self.prelude(torch.cat([x,spatial],2).flatten(0,1))
        w=self.words(query)[:,None].expand(n,4,24).reshape(n*4,24)
        scale,shift=self.film(w).chunk(2,-1)
        outputs=[]
        for _ in range(self.depth):
            v=z*(1+scale[:,:,None,None])+shift[:,:,None,None] if mode=='recurrent' else z
            z=z+.2*self.body(v)
            h=self.coda(z)
            word=w*(1+scale)+shift if mode=='late' else w
            outputs.append(self.head(torch.cat([h,word],-1)).view(n,4))
        return torch.stack(outputs)

def choose(logits,policy):
    preds=logits.argmax(-1)
    if policy.startswith('depth'):
        depth=int(policy[-1]);return preds[depth-1],torch.full_like(preds[0],depth)
    # AdaLoop's patience-one answer-stability rule, evaluated offline.
    stable=preds[1]==preds[0]
    return torch.where(stable,preds[1],preds[2]),torch.where(stable,torch.full_like(preds[0],2),torch.full_like(preds[0],3))

def evaluate(m,mode,x,tray,q,loc,target,policy):
    n=len(x);idx=torch.arange(n,device=x.device)
    first,d1=choose(m.forward_depths(x,q[:,0],mode),policy)
    s1=focused_scores(x,tray,q[:,0])[idx,first]
    group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
    node=1+group;q2=q[idx,node]
    second,d2=choose(m.forward_depths(x,q2,mode),policy)
    s2=focused_scores(x,tray,q2)[idx,second]
    return dict(accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),
                mean_selected_depth=((d1.float()+d2.float())/2).mean().item(),
                first_locator=(first==loc[:,0]).float().mean().item(),
                second_locator=(second==loc[idx,node]).float().mean().item())

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    weights=torch.tensor([.6**2,.6,1.]);weights/=weights.sum()
    rows=[]
    for seed in a.seeds:
      for mode in ('late','recurrent'):
        torch.manual_seed(seed);m=DeepLoopSender(a.width,3).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise)
            turn=(torch.arange(a.batch,device=a.device)+step)%3
            cue=q.gather(1,turn[:,None]).squeeze(1)
            goal=loc.gather(1,turn[:,None]).squeeze(1)
            logits=m.forward_depths(x,cue,mode)
            loss=sum(float(weights[t])*F.cross_entropy(logits[t],goal) for t in range(3))
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
          for test_seed in a.test_seeds:
           for noise in a.test_noises:
            x,tray,q,loc,target,_=episodes(a.test_n,test_seed,a.device,noise)
            for policy in ('depth1','depth2','depth3','stability'):
                rows.append(dict(train_seed=seed,mode=mode,test_seed=test_seed,noise=noise,policy=policy,
                                 parameters=sum(p.numel() for p in m.parameters()),
                                 **evaluate(m,mode,x,tray,q,loc,target,policy)))
        torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),weights=weights.tolist(),rows=rows),indent=2))
        print(rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[111,112,113]);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--width',type=int,default=16)
    p.add_argument('--noise',type=float,default=.1)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[1912731,1912732,1912733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.1,.2]);p.add_argument('--test-n',type=int,default=2048)
    run(p.parse_args())
