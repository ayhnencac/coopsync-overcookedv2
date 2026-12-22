"""Receiver inference from RGB glyph and candidate images only."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from visual_search_16 import episodes

def tokens(source):
    n=len(source)
    return source.reshape(n,4,3,4,4,4,4).permute(0,1,3,5,2,4,6).reshape(n,4,16,3,16)

def candidate_tokens(tray):
    n=len(tray)
    return tray.reshape(n,4,4,3,4,4,4,4).permute(0,1,2,4,6,3,5,7).reshape(n,4,4,16,3,16)

def infer_position(tray,clue):
    n=len(tray)
    t=candidate_tokens(tray)
    residual=(t-tray.mean((-1,-2))[:,:,:,None,:,None])/.18
    glyph=((F.avg_pool2d(clue,4)-.5)/.3).reshape(n,3,16)
    mismatch=(residual-glyph[:,None,None,None]).square().mean((-1,-2))
    return mismatch.min(2).values.mean(1).argmin(-1)

def score_reply(crop,candidate_tiles,position):
    n=len(crop);idx=torch.arange(n,device=crop.device)
    source=crop.reshape(n,3,4,4,4,4).permute(0,2,4,1,3,5).reshape(n,16,3,16)
    cand=candidate_tiles.reshape(n,4,3,4,4,4,4).permute(0,1,3,5,2,4,6).reshape(n,4,16,3,16)
    s=source[idx,position]-crop.mean((-1,-2))[...,None]
    t=cand[idx,:,position]-candidate_tiles.mean((-1,-2))[...,None]
    # Recover the glyph's binary pattern after tile-color normalization.
    sbits=s.mean(-2)>0;tbits=t.mean(-2)>0
    return -(sbits[:,None]!=tbits).float().sum(-1)

def scores(source,tray,position):
    n=len(source);idx=torch.arange(n,device=source.device)
    return torch.stack([score_reply(source[:,i],tray[idx,:,i],position) for i in range(4)],1)

def oracle_accuracy(source,tray,clue,loc,target,positions):
    n=len(source);idx=torch.arange(n,device=source.device)
    p0=infer_position(tray,clue[:,0]);s1=scores(source,tray,p0)[idx,loc[:,0]]
    branch=target//2;node=1+branch
    p1=infer_position(tray,clue[idx,node]);s2=scores(source,tray,p1)[idx,loc[idx,node]]
    return dict(accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),
                first_position=(p0==positions[:,0]).float().mean().item(),
                second_position=(p1==positions[idx,node]).float().mean().item())

def run(a):
    rows=[]
    for seed in a.seeds:
      for noise in a.noises:
        x,tray,clue,pos,loc,target,_=episodes(a.n,seed,a.device,noise)
        rows.append(dict(seed=seed,noise=noise,candidate_only=(target==0).float().mean().item(),
                         **oracle_accuracy(x,tray,clue,loc,target,pos)))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    for r in rows:print(r,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--n',type=int,default=1024);p.add_argument('--seeds',type=int,nargs='+',default=[2012731,2012732,2012733])
    p.add_argument('--noises',type=float,nargs='+',default=[.03,.05,.08]);run(p.parse_args())
