"""Leakage-free two-turn benchmark of existing sender checkpoints."""
import argparse,json
from pathlib import Path
import torch
from symmetric_64 import episodes,invariant_check
from analyze_64_focus import focused_scores
from train_adaptive_64 import Sender64
from train_attention_64 import AttentionSender

def evaluate(m,mode,x,tray,q,loc,target,first_score):
    idx=torch.arange(len(x),device=x.device)
    first=m(x,q[:,0],mode).argmax(-1);s1=first_score[idx,first]
    group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
    q2=q[idx,1+group];second=m(x,q2,mode).argmax(-1)
    s2=focused_scores(x,tray,q2)[idx,second]
    return dict(accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),group_accuracy=(group==target//2).float().mean().item(),first_locator=(first==loc[:,0]).float().mean().item(),second_locator=(second==loc[idx,1+group]).float().mean().item())

def run(a):
    assert len(a.train_seeds)==3
    check=invariant_check(4096,a.test_seeds[0],a.device)
    rows=[]
    for test_seed in a.test_seeds:
        for noise in a.noises:
            x,tray,q,loc,target,code=episodes(a.n,test_seed,a.device,noise)
            idx=torch.arange(len(x),device=a.device)
            sc1=focused_scores(x,tray,q[:,0]);true_group=target//2
            sc2=focused_scores(x,tray,q[idx,1+true_group])
            oracle=(sc1[idx,loc[:,0]]+sc2[idx,loc[idx,1+true_group]]).argmax(-1)
            rows.append(dict(test_seed=test_seed,noise=noise,family='control',mode='oracle',train_seed=None,accuracy=(oracle==target).float().mean().item()))
            rows.append(dict(test_seed=test_seed,noise=noise,family='control',mode='candidate_only_fixed0',train_seed=None,accuracy=(target==0).float().mean().item()))
            for train_seed in a.train_seeds:
                for mode in ['self','head','loop']:
                    m=Sender64(16).to(a.device)
                    m.load_state_dict(torch.load(Path(a.pooled)/f'{train_seed}-{mode}.pt',map_location=a.device,weights_only=True));m.eval()
                    with torch.no_grad():row=evaluate(m,mode,x,tray,q,loc,target,sc1)
                    rows.append(dict(test_seed=test_seed,noise=noise,family='pooled16',mode=mode,train_seed=train_seed,**row))
                for mode in ['late','early']:
                    m=AttentionSender(24).to(a.device)
                    m.load_state_dict(torch.load(Path(a.attention)/f'{train_seed}-{mode}.pt',map_location=a.device,weights_only=True));m.eval()
                    with torch.no_grad():row=evaluate(m,mode,x,tray,q,loc,target,sc1)
                    rows.append(dict(test_seed=test_seed,noise=noise,family='attention',mode=mode,train_seed=train_seed,**row))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),candidate_count_check=check,rows=rows),indent=2))
    for r in rows:print(r,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--pooled',required=True);p.add_argument('--attention',required=True);p.add_argument('--train-seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--test-seeds',type=int,nargs='+',default=[312731,312732,312733]);p.add_argument('--n',type=int,default=2048);p.add_argument('--noises',type=float,nargs='+',default=[.1,.2]);run(p.parse_args())
