"""Train and evaluate query-conditioned visual search over 256 RGB marks."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from symmetric_256 import episodes,invariant_check
from models_256 import PooledSender256,AttentionSender256,SpatialMaskSender256,CoordinateAttentionSender256

def focused_scores(source,tray,query):
    n=len(source)
    s=F.avg_pool2d(source.mean(2).reshape(n*4,1,32,32),2).view(n,4,256)
    t=F.avg_pool2d(tray.mean(3).reshape(n*16,1,32,32),2).view(n,4,4,256)
    s=s-s.mean(-1,keepdim=True);t=t-t.mean(-1,keepdim=True)
    sv=s.gather(-1,query[:,None,None].expand(-1,4,1)).squeeze(-1)
    tv=t.gather(-1,query[:,None,None,None].expand(-1,4,4,1)).squeeze(-1)
    return -(sv[:,None]-tv).square().transpose(1,2)

def evaluate(m,mode,x,tray,q,loc,target):
    idx=torch.arange(len(x),device=x.device)
    sc1=focused_scores(x,tray,q[:,0])
    first=m(x,q[:,0],mode).argmax(-1);s1=sc1[idx,first]
    group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
    q2=q[idx,1+group];second=m(x,q2,mode).argmax(-1)
    s2=focused_scores(x,tray,q2)[idx,second]
    true_branch=target//2
    oracle_sc=sc1[idx,loc[:,0]]+focused_scores(x,tray,q[idx,1+true_branch])[idx,loc[idx,1+true_branch]]
    return dict(accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),
                oracle=(oracle_sc.argmax(-1)==target).float().mean().item(),
                first_locator=(first==loc[:,0]).float().mean().item(),
                second_locator=(second==loc[idx,1+group]).float().mean().item())

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    invariant_check(1024,7,a.device)
    rows=[]
    modes={'pooled':['self','head','loop'],'attention':['late','early'],'spatial':['head','mask'],
           'coordinate_attention':['late','early']}
    for seed in a.seeds:
      for family in a.families:
       for mode in modes[family]:
        torch.manual_seed(seed)
        m=({'pooled':lambda:PooledSender256(16),'attention':lambda:AttentionSender256(24),
            'spatial':lambda:SpatialMaskSender256(16),
            'coordinate_attention':lambda:CoordinateAttentionSender256(24)}[family]()).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,with_candidates=False)
            turn=(torch.arange(a.batch,device=a.device)+step)%3
            cue=q.gather(1,turn[:,None]).squeeze(1)
            goal=loc.gather(1,turn[:,None]).squeeze(1)
            loss=F.cross_entropy(m(x,cue,mode),goal)
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
          for test_seed in a.test_seeds:
           for noise in a.test_noises:
            x,tray,q,loc,target,_=episodes(a.test_n,test_seed,a.device,noise)
            rows.append(dict(train_seed=seed,test_seed=test_seed,noise=noise,family=family,mode=mode,
                             parameters=sum(p.numel() for p in m.parameters()),**evaluate(m,mode,x,tray,q,loc,target)))
        torch.save(m.state_dict(),out/f'{seed}-{family}-{mode}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print(rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[81,82,83]);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--noise',type=float,default=.1)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[1212731,1212732,1212733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.1,.2]);p.add_argument('--test-n',type=int,default=1024)
    p.add_argument('--families',nargs='+',choices=['pooled','attention','spatial','coordinate_attention'],default=['pooled','attention'])
    run(p.parse_args())
