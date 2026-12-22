"""Payload-essential RGB communication with disjoint train/test clue glyphs."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from train_visual_search import VisualSearchSender
from visual_search_payload import episodes
from visual_search_payload_eval import evaluate,summary

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        torch.manual_seed(seed)
        m=VisualSearchSender().to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,_,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,
                                     with_candidates=False,template_split=0)
            node=(torch.arange(a.batch,device=a.device)+step)%3
            clue=q[torch.arange(a.batch,device=a.device),node]
            target=loc.gather(1,node[:,None]).squeeze(1)
            loss=F.cross_entropy(m(x,clue,'early'),target)
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            for split in (0,1):
                for noise in a.test_noises:
                    for test_seed in a.test_seeds:
                        x,tray,q,_,loc,y,_=episodes(a.test_n,test_seed,a.device,noise,
                                                   template_split=split)
                        sender=lambda xx,qq:m(xx,qq,'early').argmax(-1)
                        normal=summary(evaluate(sender,x,tray,q,y))
                        blank=summary(evaluate(sender,x,tray,q,y,blank=True))
                        rows.append(dict(seed=seed,split=split,noise=noise,test_seed=test_seed,
                                         accuracy=normal['accuracy'],blank_reply=blank['accuracy']))
        torch.save(m.state_dict(),out/f'{seed}-early.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print('completed',seed,rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[171,172,173])
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[11112731,11112732,11112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
