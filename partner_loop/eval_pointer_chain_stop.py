"""Evaluate actual two/three-pass text-conditioned early stopping."""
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
        x,tray,q,d,h,_,_,_,dest,y,_=episodes(a.test_n,test_seed,a.device,a.noise)
        idx=torch.arange(len(x),device=x.device)
        def oracle(xx,qq,dd,hh):
            node=(q-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
            return dest[idx,node]
        for seed in a.seeds:
            m=ChainLoopSender().to(a.device)
            m.load_state_dict(torch.load(Path(a.checkpoints)/f'{seed}.pt',
                                         map_location=a.device,weights_only=True));m.eval()
            def fixed(passes):
                return lambda xx,qq,dd,hh:m(xx,qq,dd,hh,passes=passes)[:,-1].argmax(-1)
            def text_stop(xx,qq,dd,hh):
                answer=torch.empty(len(xx),dtype=torch.long,device=xx.device)
                for hops,passes in ((1,2),(2,3)):
                    mask=hh==hops
                    if mask.any():
                        answer[mask]=m(xx[mask],qq[mask],dd[mask],hh[mask],
                                       passes=passes)[:,-1].argmax(-1)
                return answer
            stability_counts=[]
            def stability_stop(xx,qq,dd,hh):
                # Offline rule audit: evaluate all depths, then select the
                # answer and nominal stop depth. It does not time online exits.
                all_scores=m(xx,qq,dd,hh,passes=3)
                pred1=all_scores[:,0].argmax(-1)
                pred2=all_scores[:,1].argmax(-1)
                stable=pred1==pred2
                answer=torch.where(stable,pred2,all_scores[:,2].argmax(-1))
                stability_counts.append(2+(~stable).float().mean().item())
                return answer
            with torch.no_grad():
                stability=evaluate(stability_stop,x,tray,q,d,h,y)['accuracy']
                rows.append(dict(seed=seed,test_seed=test_seed,noise=a.noise,
                                 fixed2=evaluate(fixed(2),x,tray,q,d,h,y)['accuracy'],
                                 fixed3=evaluate(fixed(3),x,tray,q,d,h,y)['accuracy'],
                                 text_stop=evaluate(text_stop,x,tray,q,d,h,y)['accuracy'],
                                 stability_stop=stability,
                                 oracle=evaluate(oracle,x,tray,q,d,h,y)['accuracy'],
                                 mean_passes=2+(h==2).float().mean().item(),
                                 stability_passes=sum(stability_counts)/len(stability_counts)))
        print('completed',test_seed,flush=True)
    (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--checkpoints',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--noise',type=float,default=.08)
    p.add_argument('--seeds',type=int,nargs='+',default=[281,282,283])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[19112731,19112732,19112733])
    p.add_argument('--test-n',type=int,default=1024)
    main(p.parse_args())
