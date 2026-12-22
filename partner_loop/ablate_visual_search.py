"""Branch and visual-message controls for coordinate-free RGB requests."""
import argparse,json
from pathlib import Path
import torch
from visual_search_16 import episodes
from visual_search_eval import infer_position,score_reply,oracle_accuracy
from train_visual_search import VisualSearchSender

def run(a):
    rows=[]
    for test_seed in a.test_seeds:
      for noise in a.noises:
        x,tray,clue,pos,loc,target,_=episodes(a.n,test_seed,a.device,noise)
        idx=torch.arange(a.n,device=a.device)
        p0=infer_position(tray,clue[:,0])
        rows.append(dict(test_seed=test_seed,noise=noise,mode='control',train_seed=None,shuffled=False,
                         policy='oracle_sender',accuracy=oracle_accuracy(x,tray,clue,loc,target,pos)['accuracy']))
        rows.append(dict(test_seed=test_seed,noise=noise,mode='control',train_seed=None,shuffled=False,
                         policy='candidate_only',accuracy=(target==0).float().mean().item()))
        for seed in a.train_seeds:
          for mode in ('late','early'):
            m=VisualSearchSender().to(a.device)
            m.load_state_dict(torch.load(Path(a.checkpoints)/f'{seed}-{mode}.pt',map_location=a.device,weights_only=True));m.eval()
            with torch.no_grad():
              for shuffled in (False,True):
                c1=clue[:,0].roll(1,0) if shuffled else clue[:,0]
                first=m(x,c1,mode).argmax(-1)
                s1=score_reply(x[idx,first],tray[idx,:,first],p0)
                group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
                for policy,branch in [('adaptive',group),('fixed0',torch.zeros_like(group)),('fixed1',torch.ones_like(group)),('oracle',target//2)]:
                    node=1+branch;c2=clue[idx,node]
                    second=m(x,c2.roll(1,0) if shuffled else c2,mode).argmax(-1)
                    p1=infer_position(tray,c2)
                    s2=score_reply(x[idx,second],tray[idx,:,second],p1)
                    rows.append(dict(test_seed=test_seed,noise=noise,train_seed=seed,mode=mode,shuffled=shuffled,
                                     policy=policy,accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),
                                     group_accuracy=(group==target//2).float().mean().item()))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    from collections import defaultdict
    d=defaultdict(list)
    for r in rows:d[(r['noise'],r['mode'],r['shuffled'],r['policy'])].append(r['accuracy'])
    for k,v in sorted(d.items()):print(k,round(sum(v)/len(v),4),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--checkpoints',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--n',type=int,default=2048)
    p.add_argument('--train-seeds',type=int,nargs='+',default=[121,122,123])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[2212731,2212732,2212733])
    p.add_argument('--noises',type=float,nargs='+',default=[.05,.08]);run(p.parse_args())
