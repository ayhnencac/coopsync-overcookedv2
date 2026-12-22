"""Train compact and spatial-attention senders on the leakage-free game."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from symmetric_64 import episodes,invariant_check
from analyze_symmetric import evaluate
from analyze_64_focus import focused_scores
from train_adaptive_64 import Sender64
from train_attention_64 import AttentionSender

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    invariant_check(4096,13,a.device)
    rows=[]
    modes={'pooled':['self','head','loop'],'attention':['late','early']}
    for seed in a.seeds:
        for family in a.families:
          for mode in modes[family]:
            torch.manual_seed(seed)
            m=(Sender64(16) if family=='pooled' else AttentionSender(24)).to(a.device)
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
                        first_score=focused_scores(x,tray,q[:,0])
                        row=evaluate(m,mode,x,tray,q,loc,target,first_score)
                        rows.append(dict(train_seed=seed,test_seed=test_seed,noise=noise,family=family,mode=mode,**row))
            torch.save(m.state_dict(),out/f'{seed}-{family}-{mode}.pt')
            (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
            print(rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[41,42,43]);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--noise',type=float,default=.1)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[512731,512732,512733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.1,.2]);p.add_argument('--test-n',type=int,default=2048)
    p.add_argument('--families',nargs='+',choices=['pooled','attention'],default=['pooled','attention'])
    run(p.parse_args())
