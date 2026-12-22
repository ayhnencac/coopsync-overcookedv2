"""Multi-seed query-focused evaluation of compact sender checkpoints."""
import argparse,json
from pathlib import Path
import torch
from train_adaptive_64 import Sender64,episodes
from analyze_64_focus import focused_scores

def run(a):
    rows=[]
    for test_seed in a.test_seeds:
        for noise in a.noises:
            x,tray,q,loc,target=episodes(a.n,test_seed,a.device,noise)
            idx=torch.arange(len(x),device=a.device)
            first_score=focused_scores(x,tray,q[:,0])
            true_group=target//2
            second_score=focused_scores(x,tray,q[idx,1+true_group])
            oracle=(first_score[idx,loc[:,0]]+second_score[idx,loc[idx,1+true_group]]).argmax(-1)
            rows.append(dict(test_seed=test_seed,noise=noise,train_seed=None,width=None,mode='oracle',accuracy=(oracle==target).float().mean().item()))
            for width,path in [(16,a.width16),(64,a.width64)]:
                for train_seed in a.train_seeds:
                    for mode in ['self','head','loop']:
                        m=Sender64(width).to(a.device)
                        m.load_state_dict(torch.load(Path(path)/f'{train_seed}-{mode}.pt',map_location=a.device,weights_only=True));m.eval()
                        with torch.no_grad():
                            first=m(x,q[:,0],mode).argmax(-1);s1=first_score[idx,first]
                            group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
                            q2=q[idx,1+group];second=m(x,q2,mode).argmax(-1)
                            s2=focused_scores(x,tray,q2)[idx,second]
                            rows.append(dict(test_seed=test_seed,noise=noise,train_seed=train_seed,width=width,mode=mode,accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),group_accuracy=(group==true_group).float().mean().item(),first_locator=(first==loc[:,0]).float().mean().item(),second_locator=(second==loc[idx,1+group]).float().mean().item()))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    for r in rows:print(r,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--width16',required=True);p.add_argument('--width64',required=True);p.add_argument('--train-seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--test-seeds',type=int,nargs='+',default=[192731,192732,192733]);p.add_argument('--n',type=int,default=2048);p.add_argument('--noises',type=float,nargs='+',default=[.1,.2]);run(p.parse_args())
