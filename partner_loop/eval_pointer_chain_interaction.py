"""Held-out adaptive-versus-fixed second-request ablation."""
import argparse
import json
from pathlib import Path

import torch
from train_visual_pointer_chain_loop import ChainLoopSender
from visual_pointer_chain import episodes
from visual_pointer_chain_eval import evaluate


def main(a):
    rows=[]
    for test_seed in a.test_seeds:
        x,tray,q,d,h,_,_,_,_,target,_=episodes(a.n,test_seed,a.device,a.noise)
        for train_seed in a.train_seeds:
            model=ChainLoopSender().to(a.device)
            model.load_state_dict(torch.load(Path(a.checkpoints)/f'{train_seed}.pt',
                                             map_location=a.device,weights_only=True))
            model.eval()
            def sender(xx,qq,dd,hh):
                return model(xx,qq,dd,hh,passes=3)[:,-1].argmax(-1)
            for policy in ('adaptive','fixed0','fixed1'):
                result=evaluate(sender,x,tray,q,d,h,target,second_policy=policy)
                rows.append(dict(test_seed=test_seed,train_seed=train_seed,
                                 policy=policy,**result))
        print('completed',test_seed,flush=True)
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    for policy in ('adaptive','fixed0','fixed1'):
        vals=[r['accuracy'] for r in rows if r['policy']==policy]
        print(policy,sum(vals)/len(vals),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--checkpoints',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--noise',type=float,default=.08)
    p.add_argument('--n',type=int,default=1024)
    p.add_argument('--train-seeds',type=int,nargs='+',default=[281,282,283])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[19112731,19112732,19112733])
    main(p.parse_args())
