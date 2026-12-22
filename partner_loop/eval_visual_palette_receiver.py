"""Compare RGB reply matchers under seen and unseen tile palettes."""
import argparse
import json
from pathlib import Path

import torch
import visual_query_64


def focused_scores(source, tray, query, mode):
    n = len(source)
    idx = torch.arange(n, device=source.device)
    s = source.reshape(n,4,3,8,2,8,2).permute(0,1,3,5,2,4,6).reshape(n,4,64,3,4)
    t = tray.reshape(n,4,4,3,8,2,8,2).permute(0,1,2,4,6,3,5,7).reshape(n,4,4,64,3,4)
    sv = s[idx,:,query] - source.mean((-1,-2))[...,None]
    tv = t[idx,:,:,query] - tray.mean((-1,-2))[...,None]
    if mode == 'sign':
        sv, tv = sv.sign(), tv.sign()
    elif mode == 'unit':
        sv = sv / (sv.square().mean((-1,-2),keepdim=True).sqrt()+1e-5)
        tv = tv / (tv.square().mean((-1,-2),keepdim=True).sqrt()+1e-5)
    return -(sv[:,None]-tv).square().mean((-1,-2)).transpose(1,2)


def main(a):
    original = visual_query_64.PALETTE
    heldout = torch.tensor([[.25,.65,.65],[.65,.25,.65],
                            [.65,.50,.25],[.55,.55,.55]])
    rows=[]
    for name,palette in [('seen',original),('heldout',heldout)]:
        visual_query_64.PALETTE=palette
        for noise in a.noises:
            for test_seed in a.test_seeds:
                x,tray,q,_,loc,target,_=visual_query_64.episodes(a.n,test_seed,a.device,noise)
                idx=torch.arange(a.n,device=x.device)
                branch=target//2
                for mode in ('mse','sign','unit'):
                    first=focused_scores(x,tray,q[:,0],mode)[idx,loc[:,0]]
                    second=focused_scores(x,tray,q[idx,1+branch],mode)[idx,loc[idx,1+branch]]
                    accuracy=((first+second).argmax(-1)==target).float().mean().item()
                    rows.append(dict(palette=name,noise=noise,test_seed=test_seed,
                                     matcher=mode,oracle_accuracy=accuracy))
    visual_query_64.PALETTE=original
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    for name in ('seen','heldout'):
        for noise in a.noises:
            for mode in ('mse','sign','unit'):
                vals=[r['oracle_accuracy'] for r in rows if r['palette']==name
                      and r['noise']==noise and r['matcher']==mode]
                print(name,noise,mode,sum(vals)/len(vals),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--n',type=int,default=2048)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[1712731,1712732,1712733])
    p.add_argument('--noises',type=float,nargs='+',default=[.05,.08])
    main(p.parse_args())
