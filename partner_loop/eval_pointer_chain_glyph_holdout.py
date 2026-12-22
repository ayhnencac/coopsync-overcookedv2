"""Evaluate a visual-attention loop on disjoint RGB glyph identities."""
import argparse
import json
from pathlib import Path

import torch

from train_visual_pointer_chain_loop import ChainLoopSender
from visual_pointer_chain import episodes
from visual_pointer_chain_eval import evaluate


def main(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for parity in (0,1):
        for test_seed in a.test_seeds:
            split={'glyph_parity':parity} if a.split_kind=='value' else {
                'glyph_popcount_parity':parity}
            x,tray,q,d,h,_,_,_,dest,y,_=episodes(a.test_n,test_seed,a.device,
                                                   a.noise,**split)
            idx=torch.arange(len(x),device=x.device)
            def oracle(xx,qq,dd,hh):
                node=(q-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
                return dest[idx,node]
            for seed in a.seeds:
                m=ChainLoopSender().to(a.device)
                m.load_state_dict(torch.load(Path(a.checkpoints)/f'{seed}.pt',
                                             map_location=a.device,weights_only=True));m.eval()
                sender=lambda xx,qq,dd,hh:m(xx,qq,dd,hh)[:,2].argmax(-1)
                with torch.no_grad():
                    rows.append(dict(parity=parity,test_seed=test_seed,seed=seed,
                                     accuracy=evaluate(sender,x,tray,q,d,h,y)['accuracy'],
                                     blank_reply=evaluate(sender,x,tray,q,d,h,y,blank=True)['accuracy'],
                                     oracle=evaluate(oracle,x,tray,q,d,h,y)['accuracy']))
        print('completed parity',parity,flush=True)
    (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--checkpoints',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--noise',type=float,default=.08)
    p.add_argument('--split-kind',choices=['value','popcount'],default='value')
    p.add_argument('--seeds',type=int,nargs='+',default=[291,292,293])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[31112731,31112732,31112733])
    p.add_argument('--test-n',type=int,default=1024)
    main(p.parse_args())
