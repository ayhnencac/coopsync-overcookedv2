"""Train visual matching on one disjoint 4x4 glyph split, test the other."""
import argparse, json
from pathlib import Path
import torch
from torch.nn import functional as F
from visual_search_16 import episodes
from train_visual_search import VisualSearchSender, evaluate

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in a.seeds:
        torch.manual_seed(seed)
        model=VisualSearchSender(a.width).to(a.device)
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,clue,_,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,
                                       with_candidates=False,template_split=0)
            turn=(torch.arange(a.batch,device=a.device)+step)%3
            glyph=clue[torch.arange(a.batch,device=a.device),turn]
            goal=loc.gather(1,turn[:,None]).squeeze(1)
            loss=F.cross_entropy(model(x,glyph,'early'),goal)
            opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            for split in (0,1):
                for noise in (.05,.08):
                    for test_seed in a.test_seeds:
                        x,tray,clue,positions,loc,target,_=episodes(a.test_n,test_seed,a.device,noise,
                                                                    template_split=split)
                        m=evaluate(model,'early',x,tray,clue,positions,loc,target)
                        rows.append(dict(seed=seed,test_seed=test_seed,split=split,noise=noise,**m))
        torch.save(model.state_dict(),out/f'{seed}-early.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print('seed',seed,'rows',rows[-12:],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=[131,132,133])
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[3112731,3112732,3112733])
    p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
