"""Reply-only receiver scoring for RGB visual-template requests."""
import argparse,json
from pathlib import Path
import torch
from visual_query_64 import episodes

def focused_scores(source,tray,query):
    n=len(source);idx=torch.arange(n,device=source.device)
    s=source.reshape(n,4,3,8,2,8,2).permute(0,1,3,5,2,4,6).reshape(n,4,64,3,4)
    t=tray.reshape(n,4,4,3,8,2,8,2).permute(0,1,2,4,6,3,5,7).reshape(n,4,4,64,3,4)
    sv=s[idx,:,query]-source.mean((-1,-2))[...,None]
    tv=t[idx,:,:,query]-tray.mean((-1,-2))[...,None]
    return -(sv[:,None]-tv).square().mean((-1,-2)).transpose(1,2)

def oracle_accuracy(x,tray,q,loc,target):
    idx=torch.arange(len(x),device=x.device);branch=target//2
    a=focused_scores(x,tray,q[:,0])[idx,loc[:,0]]
    b=focused_scores(x,tray,q[idx,1+branch])[idx,loc[idx,1+branch]]
    return ((a+b).argmax(-1)==target).float().mean().item()

def run(a):
    rows=[]
    for seed in a.seeds:
      for noise in a.noises:
        x,tray,q,clue,loc,target,_=episodes(a.n,seed,a.device,noise)
        rows.append(dict(seed=seed,noise=noise,oracle=oracle_accuracy(x,tray,q,loc,target),
                         candidate_only=(target==0).float().mean().item()))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    for r in rows:print(r,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--n',type=int,default=2048);p.add_argument('--seeds',type=int,nargs='+',default=[1312731,1312732,1312733])
    p.add_argument('--noises',type=float,nargs='+',default=[.1,.2]);run(p.parse_args())
