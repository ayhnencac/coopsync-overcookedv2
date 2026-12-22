"""Adaptive two-turn RGB referential game with a branch-dependent second request."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from experiment_query import Sender,PALETTE
from evaluate_two_round import receiver_scores

def episodes(n,seed,device,noise):
    g=torch.Generator(device=device).manual_seed(seed);idx=torch.arange(n,device=device)
    q=torch.rand(n,16,device=device,generator=g).argsort(1)[:,:3]
    loc=torch.rand(n,4,device=device,generator=g).argsort(1)[:,:3]
    bits=torch.randint(2,(n,4,16),device=device,generator=g).float()
    for j in range(3):
        bits[idx,:,q[:,j]]=0;bits[idx,loc[:,j],q[:,j]]=1
    base=PALETTE.to(device)[torch.rand(n,4,device=device,generator=g).argsort(1)]
    def render(b,jitter):
        grid=F.interpolate(b.view(n*4,1,4,4),size=(8,8),mode='nearest').view(n,4,1,8,8)
        exposure=1+torch.randn(n,4,1,1,1,device=device,generator=g)*jitter
        x=base[...,None,None]*exposure+.18*(2*grid-1)
        return (x+noise*torch.randn(x.shape,device=device,generator=g)).clamp(0,1)
    source=render(bits,0);target=torch.randint(4,(n,),device=device,generator=g)
    tray=[]
    for k in range(4):
        b=bits.clone();different_group=((target//2)!=(k//2))
        b[idx[different_group],loc[different_group,0],q[different_group,0]]=0
        # Within each group, one candidate is altered at the group's branch mark.
        branch=1 if k<2 else 2
        if k<2: flip=(k!=(target%2))
        else: flip=((k-2)!=(target%2))
        b[idx[flip],loc[flip,branch],q[flip,branch]]=0
        tray.append(render(b,.2))
    return source,torch.stack(tray,1),q,loc,target

def evaluate(model,mode,x,tray,q,loc,target):
    sc=receiver_scores(x,tray);idx=torch.arange(len(x),device=x.device)
    first=model(x,q[:,0],mode).argmax(-1)
    s1=sc[idx,first]
    group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
    second_q=q[idx,1+group]
    second_loc=loc[idx,1+group]
    second=model(x,second_q,mode).argmax(-1)
    final=(s1+sc[idx,second]).argmax(-1)
    return dict(accuracy=(final==target).float().mean().item(),group_accuracy=(group==target//2).float().mean().item(),first_locator=(first==loc[:,0]).float().mean().item(),second_locator=(second==second_loc).float().mean().item(),second_query_accuracy=(group==target//2).float().mean().item(),repeat_rate=(first==second).float().mean().item())

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        for mode in ['self','head','loop']:
            torch.manual_seed(seed);m=Sender(a.width).to(a.device);opt=torch.optim.AdamW(m.parameters(),lr=.002)
            for step in range(a.steps):
                x,tray,q,loc,y=episodes(96,seed*100000+step,a.device,a.noise)
                turn=(torch.arange(len(x),device=a.device)+step)%3
                cue=q.gather(1,turn[:,None]).squeeze(1);goal=loc.gather(1,turn[:,None]).squeeze(1)
                loss=F.cross_entropy(m(x,cue,mode),goal)
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for test_seed in a.test_seeds:
                    x,tray,q,loc,y=episodes(a.test_n,test_seed,a.device,a.noise)
                    row=dict(seed=seed,mode=mode,width=a.width,test_seed=test_seed,**evaluate(m,mode,x,tray,q,loc,y));rows.append(row)
            torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
            (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
            print(rows[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--steps',type=int,default=3000);p.add_argument('--width',type=int,default=8);p.add_argument('--noise',type=float,default=.1);p.add_argument('--test-seeds',type=int,nargs='+',default=[81231,81232,81233]);p.add_argument('--test-n',type=int,default=2048);run(p.parse_args())
