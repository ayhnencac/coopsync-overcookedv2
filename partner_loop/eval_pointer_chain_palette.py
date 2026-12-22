"""Test trained pointer-chain senders on held-out scene seeds and RGB palettes."""
import argparse
import json
from pathlib import Path

import torch

from train_visual_pointer_chain import ChainSender
from train_visual_pointer_chain_loop import ChainLoopSender
from visual_pointer_chain import episodes
from visual_pointer_chain_eval import evaluate

NEW_PALETTE=[[.2,.7,.7],[.7,.2,.7],[.7,.5,.2],[.5,.5,.5]]


def main(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for palette_name,palette in (('train',None),('unseen',NEW_PALETTE)):
        for test_seed in a.test_seeds:
            x,tray,q,d,h,_,_,_,dest,y,_=episodes(a.test_n,test_seed,a.device,a.noise,
                                                   palette_override=palette,
                                                   avoid_self_pointer=a.avoid_self_pointer)
            idx=torch.arange(len(x),device=x.device)
            def oracle(xx,qq,dd,hh):
                node=(q-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
                return dest[idx,node]
            with torch.no_grad():
                ceiling=evaluate(oracle,x,tray,q,d,h,y)['accuracy']
                for kind,folder,seeds in (('structured',a.structured,(271,272,273)),
                                          ('loop_no_aux',a.no_aux,(281,282,283)),
                                          ('loop_visual_attention',a.visual_attention,(281,282,283))):
                    for seed in seeds:
                        m=(ChainSender() if kind=='structured' else ChainLoopSender()).to(a.device)
                        m.load_state_dict(torch.load(Path(folder)/f'{seed}.pt',map_location=a.device,
                                                     weights_only=True));m.eval()
                        if kind=='structured':
                            sender=lambda xx,qq,dd,hh:m(xx,qq,dd,hh).argmax(-1)
                        else:
                            sender=lambda xx,qq,dd,hh:m(xx,qq,dd,hh)[:,2].argmax(-1)
                        accuracy=evaluate(sender,x,tray,q,d,h,y)['accuracy']
                        wrong_depth=evaluate(sender,x,tray,q,d,h,y,wrong_depth=True)['accuracy']
                        rows.append(dict(palette=palette_name,test_seed=test_seed,
                                         model=kind,seed=seed,accuracy=accuracy,
                                         wrong_depth=wrong_depth,oracle=ceiling))
        print('completed palette',palette_name,flush=True)
    (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--structured',required=True);p.add_argument('--no-aux',required=True)
    p.add_argument('--visual-attention',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--noise',type=float,default=.08)
    p.add_argument('--avoid-self-pointer',action='store_true')
    p.add_argument('--test-seeds',type=int,nargs='+',default=[29112731,29112732,29112733])
    p.add_argument('--test-n',type=int,default=1024)
    main(p.parse_args())
