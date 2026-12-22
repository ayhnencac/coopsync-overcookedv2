"""Measure sender tile accuracy separately for one- and two-hop requests."""
import argparse
import json
from pathlib import Path

import torch

from train_visual_pointer_chain_loop import ChainLoopSender
from visual_pointer_chain import episodes


def main(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for test_seed in a.test_seeds:
        x,_,q,d,h,_,_,_,dest,_,_=episodes(a.test_n,test_seed,a.device,a.noise,
                                           with_candidates=False)
        idx=torch.arange(len(x),device=x.device)
        for kind,folder in (('no_aux',a.no_aux),('visual_attention',a.visual_attention)):
            for seed in a.seeds:
                m=ChainLoopSender().to(a.device)
                m.load_state_dict(torch.load(Path(folder)/f'{seed}.pt',map_location=a.device,
                                             weights_only=True));m.eval()
                with torch.no_grad():
                    for node in range(3):
                        logits=m(x,q[:,node],d[:,node],h[:,node])
                        pred2=logits[:,1].argmax(-1)
                        pred3=logits[:,2].argmax(-1)
                        adaptive=torch.where(h[:,node]==1,pred2,pred3)
                        for hop in (1,2):
                            mask=h[:,node]==hop
                            rows.append(dict(model=kind,seed=seed,test_seed=test_seed,
                                             node=node,hop=hop,count=int(mask.sum()),
                                             tile_accuracy=(pred3[mask]==dest[:,node][mask]).float().mean().item(),
                                             tile_depth2=(pred2[mask]==dest[:,node][mask]).float().mean().item(),
                                             tile_text_stop=(adaptive[mask]==dest[:,node][mask]).float().mean().item()))
        print('completed',test_seed,flush=True)
    (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--no-aux',required=True);p.add_argument('--visual-attention',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--noise',type=float,default=.08)
    p.add_argument('--seeds',type=int,nargs='+',default=[281,282,283])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[19112731,19112732,19112733])
    p.add_argument('--test-n',type=int,default=1024)
    main(p.parse_args())
