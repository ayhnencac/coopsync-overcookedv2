"""Matched sender training for three-turn, eight-candidate RGB relay."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from train_visual_search import VisualSearchSender
from visual_search_payload_8 import episodes
from visual_search_payload_8_eval import evaluate

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
      for mode in ('late','early'):
        torch.manual_seed(seed)
        m=VisualSearchSender(a.width).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,_,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,
                                     with_candidates=False)
            node=(torch.arange(a.batch,device=a.device)+step)%7
            clue=q[torch.arange(a.batch,device=a.device),node]
            goal=loc.gather(1,node[:,None]).squeeze(1)
            loss=F.cross_entropy(m(x,clue,mode),goal)
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
          for noise in a.test_noises:
            for test_seed in a.test_seeds:
              x,tray,q,_,loc,y,_=episodes(a.test_n,test_seed,a.device,noise)
              sender=lambda xx,qq:m(xx,qq,mode).argmax(-1)
              row=evaluate(sender,x,tray,q,y)
              blank=evaluate(sender,x,tray,q,y,blank=True)
              idx=torch.arange(len(x),device=x.device)
              def oracle(xx,qq):
                  node=(q-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
                  return loc[idx,node]
              ceiling=evaluate(oracle,x,tray,q,y)
              rows.append(dict(train_seed=seed,mode=mode,noise=noise,test_seed=test_seed,
                               parameters=sum(p.numel() for p in m.parameters()),
                               **row,blank_reply=blank['accuracy'],oracle=ceiling['accuracy'],
                               candidate_only=(y==0).float().mean().item()))
        torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print('completed',seed,mode,rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--width',type=int,default=32)
    p.add_argument('--seeds',type=int,nargs='+',default=[161,162,163])
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[9112731,9112732,9112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
