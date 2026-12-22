"""Query-focused receiver evaluation for matched spatial-attention senders."""
import argparse,json
from pathlib import Path
import torch
from train_attention_64 import AttentionSender
from train_adaptive_64 import episodes
from analyze_64_focus import focused_scores

def run(a):
    rows=[]
    for seed in a.test_seeds:
        for noise in a.noises:
            x,tray,q,loc,target=episodes(a.n,seed,a.device,noise);idx=torch.arange(len(x),device=a.device)
            first_score=focused_scores(x,tray,q[:,0])
            oracle_branch=target//2
            oracle_second=focused_scores(x,tray,q[idx,1+oracle_branch])
            rows.append(dict(train_seed=None,test_seed=seed,noise=noise,mode='oracle',accuracy=((first_score[idx,loc[:,0]]+oracle_second[idx,loc[idx,1+oracle_branch]]).argmax(-1)==target).float().mean().item()))
            for train_seed in a.train_seeds:
                for mode in ['late','early']:
                    m=AttentionSender(a.channels).to(a.device);m.load_state_dict(torch.load(Path(a.models)/f'{train_seed}-{mode}.pt',map_location=a.device,weights_only=True));m.eval()
                    with torch.no_grad():
                        first=m(x,q[:,0],mode).argmax(-1);s1=first_score[idx,first]
                        group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
                        second_q=q[idx,1+group];second=m(x,second_q,mode).argmax(-1)
                        s2=focused_scores(x,tray,second_q)[idx,second]
                        rows.append(dict(train_seed=train_seed,test_seed=seed,noise=noise,mode=mode,accuracy=((s1+s2).argmax(-1)==target).float().mean().item(),group_accuracy=(group==target//2).float().mean().item(),first_locator=(first==loc[:,0]).float().mean().item(),second_locator=(second==loc[idx,1+group]).float().mean().item()))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    for r in rows:print(r,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--models',required=True);p.add_argument('--channels',type=int,default=24);p.add_argument('--train-seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--test-seeds',type=int,nargs='+',default=[192731,192732,192733]);p.add_argument('--n',type=int,default=2048);p.add_argument('--noises',type=float,nargs='+',default=[.1,.2]);run(p.parse_args())
