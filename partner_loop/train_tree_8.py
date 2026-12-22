"""Train visual senders on the leakage-free three-turn task."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from tree_8 import episodes,invariant_check
from eval_tree_8 import evaluate,oracle_accuracy
from train_adaptive_64 import Sender64
from train_attention_64 import AttentionSender

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    invariant_check(4096,19,a.device)
    rows=[]
    for seed in a.seeds:
      for family,mode in [('pooled','self'),('pooled','head'),('pooled','loop'),('attention','late'),('attention','early')]:
        torch.manual_seed(seed)
        m=(Sender64(16) if family=='pooled' else AttentionSender(24)).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,loc,target,_=episodes(a.batch,seed*100000+step,a.device,a.noise)
            # Supervise the three requests B would ask on the target path.
            path=torch.stack((torch.zeros_like(target),1+target//4,3+target//2),1)
            turn=(torch.arange(a.batch,device=a.device)+step)%3
            node=path.gather(1,turn[:,None])
            cue=q.gather(1,node).squeeze(1)
            goal=loc.gather(1,node).squeeze(1)
            loss=F.cross_entropy(m(x,cue,mode),goal)
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            for test_seed in a.test_seeds:
              for noise in a.test_noises:
                x,tray,q,loc,target,_=episodes(a.test_n,test_seed,a.device,noise)
                for policy in ('adaptive','fixed','oracle'):
                    result=evaluate(m,mode,x,tray,q,target,policy)
                    rows.append(dict(train_seed=seed,family=family,mode=mode,test_seed=test_seed,noise=noise,
                                     policy=policy,accuracy=result['accuracy']))
        torch.save(m.state_dict(),out/f'{seed}-{family}-{mode}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print(rows[-3:],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[71,72,73]);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--noise',type=float,default=.1)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[912731,912732,912733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.1,.2]);p.add_argument('--test-n',type=int,default=2048)
    run(p.parse_args())
