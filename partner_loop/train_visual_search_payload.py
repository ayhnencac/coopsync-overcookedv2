"""Train query-before/after-pooling sender on payload-essential RGB relay."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from visual_search_payload import episodes,invariant_check
from visual_search_payload_eval import evaluate,summary,infer_locus
from train_visual_search import VisualSearchSender

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    invariant_check(512,7,a.device)
    rows=[]
    for seed in a.seeds:
      for mode in ('late','early'):
        torch.manual_seed(seed)
        m=VisualSearchSender(a.width).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,clue,_,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,
                                       with_candidates=False)
            turn=(torch.arange(a.batch,device=a.device)+step)%3
            q=clue[torch.arange(a.batch,device=a.device),turn]
            target=loc.gather(1,turn[:,None]).squeeze(1)
            loss=F.cross_entropy(m(x,q,mode),target)
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
          for noise in a.test_noises:
            for test_seed in a.test_seeds:
              x,tray,clue,pos,loc,target,_=episodes(a.test_n,test_seed,a.device,noise)
              sender=lambda xx,qq:m(xx,qq,mode).argmax(-1)
              normal=summary(evaluate(sender,x,tray,clue,target))
              blank=summary(evaluate(sender,x,tray,clue,target,blank=True))
              idx=torch.arange(len(x),device=x.device)
              def oracle(xx,qq):
                  which=(clue-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
                  return loc[idx,which]
              oracle_result=summary(evaluate(oracle,x,tray,clue,target))
              tile,pos2=infer_locus(tray,clue[:,0])
              rows.append(dict(train_seed=seed,mode=mode,noise=noise,test_seed=test_seed,
                               parameters=sum(p.numel() for p in m.parameters()),
                               accuracy=normal['accuracy'],first_group=normal['first_group'],
                               blank_reply=blank['accuracy'],oracle=oracle_result['accuracy'],
                               receiver_tile=(tile==loc[:,0]).float().mean().item(),
                               receiver_position=(pos2==pos[:,0]).float().mean().item(),
                               candidate_only=(target==0).float().mean().item()))
        torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print('completed',seed,mode,rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--seeds',type=int,nargs='+',default=[151,152,153])
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[5112731,5112732,5112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
