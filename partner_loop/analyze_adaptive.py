"""Isolate value of the adaptive second request and partner feedback."""
import argparse,json
from pathlib import Path
import torch
from experiment_query import Sender
from train_adaptive import episodes
from evaluate_two_round import receiver_scores

def run(a):
    rows=[]
    for noise in a.noises:
        x,tray,q,loc,target=episodes(a.n,a.seed,a.device,noise)
        sc=receiver_scores(x,tray);idx=torch.arange(len(x),device=a.device)
        oracle_sc=sc[idx,loc[:,0]]+sc[idx,loc[idx,1+target//2]]
        rows.append(dict(noise=noise,width=None,mode='oracle',condition='oracle',accuracy=(oracle_sc.argmax(-1)==target).float().mean().item()))
        for width,job in [(8,a.width8),(32,a.width32),(64,a.width64)]:
            for mode in ['self','head','loop']:
                m=Sender(width).to(a.device);m.load_state_dict(torch.load(Path(job)/f'{a.train_seed}-{mode}.pt',map_location=a.device,weights_only=True));m.eval()
                with torch.no_grad():
                    for condition,first_q in [('normal',q[:,0]),('first_cue_shuffled',q[:,0].roll(1))]:
                        s1=m(x,first_q,mode).argmax(-1);likelihood=sc[idx,s1]
                        group=(torch.logsumexp(likelihood[:,2:],-1)>torch.logsumexp(likelihood[:,:2],-1)).long()
                        random_branch=torch.randint(2,(len(x),),generator=torch.Generator(device=a.device).manual_seed(a.seed+8),device=a.device)
                        for policy,branch in [('adaptive',group),('fixed',torch.zeros_like(group)),('random',random_branch),('oracle',target//2)]:
                            q2=q[idx,1+branch];s2=m(x,q2,mode).argmax(-1)
                            pred=(likelihood+sc[idx,s2]).argmax(-1)
                            rows.append(dict(noise=noise,width=width,mode=mode,condition=condition,policy=policy,accuracy=(pred==target).float().mean().item(),group_accuracy=(group==target//2).float().mean().item(),first_locator=(s1==loc[:,0]).float().mean().item(),second_locator=(s2==loc[idx,1+branch]).float().mean().item()))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    for r in rows:print(r,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--width8',required=True);p.add_argument('--width32',required=True);p.add_argument('--width64',required=True);p.add_argument('--train-seed',type=int,default=11);p.add_argument('--seed',type=int,default=937123);p.add_argument('--n',type=int,default=4096);p.add_argument('--noises',type=float,nargs='+',default=[.1,.2]);run(p.parse_args())
