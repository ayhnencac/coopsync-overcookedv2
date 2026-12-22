"""Audit learned loop depth and visual attention on held-out chain scenes."""
import argparse
import json
from pathlib import Path

import torch

from train_visual_pointer_chain_loop import ChainLoopSender
from visual_pointer_chain import episodes
from visual_pointer_chain_eval import evaluate


def main(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for test_seed in a.test_seeds:
        x,tray,q,d,h,pos,tile,first,dest,y,_=episodes(a.test_n,test_seed,a.device,a.noise)
        idx=torch.arange(len(x),device=x.device)
        for kind,folder in (('no_aux',a.no_aux),('visual_cot',a.visual_cot)):
            for seed in a.seeds:
                m=ChainLoopSender().to(a.device)
                m.load_state_dict(torch.load(Path(folder)/f'{seed}.pt',map_location=a.device,
                                             weights_only=True))
                m.eval()
                with torch.no_grad():
                    record=dict(model=kind,seed=seed,test_seed=test_seed,noise=a.noise)
                    for depth in range(3):
                        sender=lambda xx,qq,dd,hh,depth=depth:m(xx,qq,dd,hh)[:,depth].argmax(-1)
                        record[f'joint_depth{depth+1}']=evaluate(sender,x,tray,q,d,h,y)['accuracy']
                    _,attention=m(x,q[:,0],d[:,0],h[:,0],True)
                    glyph=tile[:,0]*16+pos[:,0]
                    pointer=glyph+torch.where(d[:,0]==0,-1,1)
                    second=first[:,0]*16+15
                    for j,truth in enumerate((glyph,pointer,
                                               torch.where(h[:,0]==2,second,pointer))):
                        record[f'attention_depth{j+1}']=(attention[:,j].argmax(-1)==truth).float().mean().item()
                    rows.append(record)
        print('completed test seed',test_seed,flush=True)
    (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--no-aux',required=True);p.add_argument('--visual-cot',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--noise',type=float,default=.08)
    p.add_argument('--seeds',type=int,nargs='+',default=[281,282,283])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[19112731,19112732,19112733])
    p.add_argument('--test-n',type=int,default=1024)
    main(p.parse_args())
