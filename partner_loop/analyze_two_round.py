"""Oracle, random, cue-swapped, and noise-stress controls."""
import argparse,json
from pathlib import Path
import torch
from experiment_query import Sender
from evaluate_two_round import episodes,receiver_scores

def run(a):
    rows=[]
    for noise in a.noises:
        x,tray,q1,q2,l1,l2,y=episodes(a.n,a.seed,a.device,noise)
        sc=receiver_scores(x,tray);idx=torch.arange(len(x),device=a.device)
        g=torch.Generator(device=a.device).manual_seed(a.seed+7)
        r1=torch.randint(4,(len(x),),device=a.device,generator=g);r2=torch.randint(4,(len(x),),device=a.device,generator=g)
        for name,s1,s2 in [('oracle',l1,l2),('random',r1,r2)]:
            rows.append(dict(noise=noise,width=None,mode=name,condition='normal',accuracy=((sc[idx,s1]+sc[idx,s2]).argmax(-1)==y).float().mean().item(),loc1=(s1==l1).float().mean().item(),loc2=(s2==l2).float().mean().item()))
        for width,job in [(8,a.width8),(32,a.width32),(64,a.width64)]:
            for mode in ['self','head','loop']:
                m=Sender(width).to(a.device)
                m.load_state_dict(torch.load(Path(job)/f'{a.train_seed}-{mode}.pt',map_location=a.device,weights_only=True));m.eval()
                with torch.no_grad():
                    for condition,qa,qb in [('normal',q1,q2),('cue_swapped',q1.roll(1),q2.roll(1))]:
                        s1=m(x,qa,mode).argmax(-1);s2=m(x,qb,mode).argmax(-1)
                        rows.append(dict(noise=noise,width=width,mode=mode,condition=condition,accuracy=((sc[idx,s1]+sc[idx,s2]).argmax(-1)==y).float().mean().item(),loc1=(s1==l1).float().mean().item(),loc2=(s2==l2).float().mean().item()))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    for row in rows:print(row,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--width8',required=True);p.add_argument('--width32',required=True);p.add_argument('--width64',required=True);p.add_argument('--train-seed',type=int,default=11);p.add_argument('--seed',type=int,default=893174);p.add_argument('--n',type=int,default=4096);p.add_argument('--noises',type=float,nargs='+',default=[.1,.2,.3]);run(p.parse_args())
