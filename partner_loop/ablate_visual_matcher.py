"""Communication and branch controls for trained RGB-glyph matcher."""
import argparse,json
from pathlib import Path
import torch
from visual_query_64 import episodes
from visual_query_eval import focused_scores
from train_visual_matcher import VisualTemplateMatcher

def run(a):
    rows=[]
    for test_seed in a.test_seeds:
      for noise in a.noises:
        x,tray,q,clue,loc,target,_=episodes(a.n,test_seed,a.device,noise)
        idx=torch.arange(a.n,device=a.device)
        first_scores=focused_scores(x,tray,q[:,0])
        for seed in a.train_seeds:
            m=VisualTemplateMatcher().to(a.device)
            m.load_state_dict(torch.load(Path(a.checkpoints)/f'{seed}.pt',map_location=a.device,weights_only=True));m.eval()
            with torch.no_grad():
              for shuffled in (False,True):
                c1=clue[:,0].roll(1,0) if shuffled else clue[:,0]
                first=m(x,q[:,0],c1).argmax(-1)
                s1=first_scores[idx,first]
                group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
                for policy,branch in [('adaptive',group),('fixed0',torch.zeros_like(group)),('fixed1',torch.ones_like(group)),('oracle',target//2)]:
                    node=1+branch;q2=q[idx,node];c2=clue[idx,node]
                    if shuffled:c2=c2.roll(1,0)
                    second=m(x,q2,c2).argmax(-1)
                    s2=focused_scores(x,tray,q2)[idx,second]
                    rows.append(dict(test_seed=test_seed,noise=noise,train_seed=seed,shuffled_clue=shuffled,policy=policy,
                                     accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),
                                     group_accuracy=(group==target//2).float().mean().item()))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    from collections import defaultdict
    d=defaultdict(list)
    for r in rows:d[(r['noise'],r['shuffled_clue'],r['policy'])].append(r['accuracy'])
    for k,v in sorted(d.items()):print(k,round(sum(v)/len(v),4),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--checkpoints',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--n',type=int,default=2048)
    p.add_argument('--train-seeds',type=int,nargs='+',default=[101,102,103])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[1612731,1612732,1612733])
    p.add_argument('--noises',type=float,nargs='+',default=[.05,.08]);run(p.parse_args())
