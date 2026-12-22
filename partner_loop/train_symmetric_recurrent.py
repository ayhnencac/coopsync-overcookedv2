"""Weight-tied partner-conditioned visual passes on the symmetric game."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from symmetric_64 import episodes
from analyze_symmetric import evaluate
from analyze_64_focus import focused_scores
from train_recurrent_64 import RecurrentSender64

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for depth in a.depths:
      for seed in a.seeds:
        for mode in ('late','recurrent'):
            torch.manual_seed(seed)
            m=RecurrentSender64(a.width,depth).to(a.device)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            for step in range(a.steps):
                x,_,q,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise)
                turn=(torch.arange(a.batch,device=a.device)+step)%3
                cue=q.gather(1,turn[:,None]).squeeze(1)
                goal=loc.gather(1,turn[:,None]).squeeze(1)
                loss=F.cross_entropy(m(x,cue,mode),goal)
                opt.zero_grad();loss.backward();opt.step()
            m.eval()
            with torch.no_grad():
                for test_seed in a.test_seeds:
                    for noise in a.test_noises:
                        x,tray,q,loc,target,_=episodes(a.test_n,test_seed,a.device,noise)
                        score=focused_scores(x,tray,q[:,0])
                        rows.append(dict(depth=depth,train_seed=seed,test_seed=test_seed,noise=noise,mode=mode,
                                         parameters=sum(p.numel() for p in m.parameters()),
                                         **evaluate(m,mode,x,tray,q,loc,target,score)))
            torch.save(m.state_dict(),out/f'{depth}-{seed}-{mode}.pt')
            (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
            print(rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--depths',type=int,nargs='+',default=[1,2,3]);p.add_argument('--seeds',type=int,nargs='+',default=[61,62,63])
    p.add_argument('--steps',type=int,default=3000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--width',type=int,default=16);p.add_argument('--noise',type=float,default=.1)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[712731,712732,712733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.1,.2]);p.add_argument('--test-n',type=int,default=2048)
    run(p.parse_args())
