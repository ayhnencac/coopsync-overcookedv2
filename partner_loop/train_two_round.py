"""Train both conditioning methods on the exact two-turn scene distribution."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from experiment_query import Sender
from evaluate_two_round import episodes,receiver_scores

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in args.seeds:
        for mode in ['self','head','loop']:
            torch.manual_seed(seed);model=Sender(args.width).to(args.device)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            for step in range(args.steps):
                x,tray,q1,q2,l1,l2,y=episodes(96,seed*100000+step,args.device,args.noise)
                choose=(torch.arange(len(x),device=args.device)+step)%2==0
                q=torch.where(choose,q1,q2);loc=torch.where(choose,l1,l2)
                loss=F.cross_entropy(model(x,q,mode),loc)
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for test_seed in args.test_seeds:
                    x,tray,q1,q2,l1,l2,y=episodes(args.test_n,test_seed,args.device,args.noise)
                    sc=receiver_scores(x,tray);idx=torch.arange(len(x),device=args.device)
                    s1=model(x,q1,mode).argmax(-1);s2=model(x,q2,mode).argmax(-1)
                    pred1=sc[idx,s1].argmax(-1)
                    pred2=(sc[idx,s1]+sc[idx,s2]).argmax(-1)
                    rows.append(dict(seed=seed,mode=mode,test_seed=test_seed,width=args.width,round1=(pred1==y).float().mean().item(),round2=(pred2==y).float().mean().item(),locator1=(s1==l1).float().mean().item(),locator2=(s2==l2).float().mean().item(),repeat=(s1==s2).float().mean().item()))
            torch.save(model.state_dict(),out/f'{seed}-{mode}.pt')
            (out/'results.json').write_text(json.dumps(dict(config=vars(args),rows=rows),indent=2))
            print(rows[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--steps',type=int,default=2000);p.add_argument('--width',type=int,default=8);p.add_argument('--noise',type=float,default=.1);p.add_argument('--test-seeds',type=int,nargs='+',default=[71231,71232,71233]);p.add_argument('--test-n',type=int,default=2048);run(p.parse_args())
