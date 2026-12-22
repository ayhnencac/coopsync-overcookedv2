"""Appearance-noise difficulty sweep of exact-distribution sender checkpoints."""
import argparse,json
from pathlib import Path
import torch
from symmetric_64 import episodes
from analyze_symmetric import evaluate
from analyze_64_focus import focused_scores
from train_adaptive_64 import Sender64
from train_attention_64 import AttentionSender

def run(a):
    rows=[]
    for noise in a.noises:
        for test_seed in a.test_seeds:
            x,tray,q,loc,target,_=episodes(a.n,test_seed,a.device,noise)
            idx=torch.arange(a.n,device=a.device)
            s1=focused_scores(x,tray,q[:,0]);branch=target//2
            s2=focused_scores(x,tray,q[idx,1+branch])
            oracle=(s1[idx,loc[:,0]]+s2[idx,loc[idx,1+branch]]).argmax(-1)
            rows.append(dict(noise=noise,test_seed=test_seed,family='control',mode='oracle',train_seed=None,
                             accuracy=(oracle==target).float().mean().item()))
            for seed in a.train_seeds:
                for family,mode in [('pooled','self'),('pooled','head'),('pooled','loop'),('attention','late'),('attention','early')]:
                    m=(Sender64(16) if family=='pooled' else AttentionSender(24)).to(a.device)
                    m.load_state_dict(torch.load(Path(a.checkpoints)/f'{seed}-{family}-{mode}.pt',map_location=a.device,weights_only=True));m.eval()
                    with torch.no_grad():row=evaluate(m,mode,x,tray,q,loc,target,s1)
                    rows.append(dict(noise=noise,test_seed=test_seed,family=family,mode=mode,train_seed=seed,**row))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    from collections import defaultdict
    d=defaultdict(list)
    for r in rows:d[(r['noise'],r['family'],r['mode'])].append(r['accuracy'])
    for k,v in sorted(d.items()):print(k,round(sum(v)/len(v),4),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--checkpoints',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--n',type=int,default=2048)
    p.add_argument('--noises',type=float,nargs='+',default=[.1,.2,.3,.4,.5])
    p.add_argument('--train-seeds',type=int,nargs='+',default=[41,42,43])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[612731,612732,612733])
    run(p.parse_args())
