"""Adaptive versus fixed second requests on the symmetric RGB game."""
import argparse,json
from pathlib import Path
import torch
from symmetric_64 import episodes
from analyze_64_focus import focused_scores
from train_adaptive_64 import Sender64

def run(a):
    rows=[]
    for seed in a.test_seeds:
        x,tray,q,loc,target,_=episodes(a.n,seed,a.device,a.noise)
        idx=torch.arange(a.n,device=a.device)
        s1=focused_scores(x,tray,q[:,0])
        for train_seed in a.train_seeds:
            m=Sender64(16).to(a.device)
            name=f'{train_seed}-pooled-loop.pt' if a.checkpoint_format=='symmetric' else f'{train_seed}-loop.pt'
            m.load_state_dict(torch.load(Path(a.pooled)/name,map_location=a.device,weights_only=True));m.eval()
            with torch.no_grad():
                for cue in ('normal','shuffled'):
                    first=m(x,q[:,0] if cue=='normal' else q[:,0].roll(1),'loop').argmax(-1)
                    first_scores=s1[idx,first]
                    group=(torch.logsumexp(first_scores[:,2:],-1)>torch.logsumexp(first_scores[:,:2],-1)).long()
                    for policy,branch in [('adaptive',group),('fixed0',torch.zeros_like(group)),('fixed1',torch.ones_like(group)),('oracle',target//2)]:
                        second_q=q[idx,1+branch]
                        second=m(x,second_q,'loop').argmax(-1)
                        second_scores=focused_scores(x,tray,second_q)[idx,second]
                        pred=(first_scores+second_scores).argmax(-1)
                        rows.append(dict(test_seed=seed,train_seed=train_seed,cue=cue,policy=policy,
                                         accuracy=(pred==target).float().mean().item(),
                                         group_accuracy=(group==target//2).float().mean().item()))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    from collections import defaultdict
    d=defaultdict(list)
    for r in rows:d[(r['cue'],r['policy'])].append(r['accuracy'])
    for k,v in sorted(d.items()):print(k,round(sum(v)/len(v),4),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--pooled',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--n',type=int,default=2048)
    p.add_argument('--noise',type=float,default=.2);p.add_argument('--train-seeds',type=int,nargs='+',default=[11,22,33])
    p.add_argument('--checkpoint-format',choices=['legacy','symmetric'],default='legacy')
    p.add_argument('--test-seeds',type=int,nargs='+',default=[312731,312732,312733])
    run(p.parse_args())
