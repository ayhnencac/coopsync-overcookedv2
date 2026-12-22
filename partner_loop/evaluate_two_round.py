"""Two visual-query turns; four candidate scenes require two separate clues."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from experiment_query import Sender,PALETTE

def episodes(n,seed,device,noise):
    g=torch.Generator(device=device).manual_seed(seed);idx=torch.arange(n,device=device)
    q1=torch.randint(16,(n,),device=device,generator=g)
    q2=(q1+1+torch.randint(15,(n,),device=device,generator=g))%16
    l1=torch.randint(4,(n,),device=device,generator=g)
    l2=(l1+1+torch.randint(3,(n,),device=device,generator=g))%4
    bits=torch.randint(2,(n,4,16),device=device,generator=g).float()
    bits[idx,:,q1]=0;bits[idx,:,q2]=0
    bits[idx,l1,q1]=1;bits[idx,l2,q2]=1
    base=PALETTE.to(device)[torch.rand(n,4,device=device,generator=g).argsort(1)]
    def render(b,jitter):
        grid=F.interpolate(b.view(n*4,1,4,4),size=(8,8),mode='nearest').view(n,4,1,8,8)
        exposure=1+torch.randn(n,4,1,1,1,device=device,generator=g)*jitter
        x=base[...,None,None]*exposure+.18*(2*grid-1)
        return (x+noise*torch.randn(x.shape,device=device,generator=g)).clamp(0,1)
    source=render(bits,0)
    target=torch.randint(4,(n,),device=device,generator=g)
    tray=[]
    for k in range(4):
        b=bits.clone()
        wrong1=((target^k)&1).bool();wrong2=((target^k)&2).bool()
        b[idx[wrong1],l1[wrong1],q1[wrong1]]=0
        b[idx[wrong2],l2[wrong2],q2[wrong2]]=0
        tray.append(render(b,.2))
    return source,torch.stack(tray,1),q1,q2,l1,l2,target

def receiver_scores(source,tray):
    a=source.mean(2,keepdim=True);b=tray.mean(3,keepdim=True)
    a=a-a.mean((-1,-2),keepdim=True);b=b-b.mean((-1,-2),keepdim=True)
    return -(a[:,None]-b).square().mean((-1,-2,-3)).transpose(1,2)

def run(args):
    x,tray,q1,q2,l1,l2,target=episodes(args.n,args.seed,args.device,args.noise)
    sc=receiver_scores(x,tray);idx=torch.arange(len(x),device=args.device);rows=[]
    for mode in ['self','head','loop']:
        m=Sender(args.width).to(args.device)
        m.load_state_dict(torch.load(Path(args.models)/f'{args.train_seed}-{mode}.pt',map_location=args.device,weights_only=True));m.eval()
        with torch.no_grad():
            s1=m(x,q1,mode).argmax(-1);s2=m(x,q2,mode).argmax(-1)
            likelihood1=sc[idx,s1]
            likelihood2=likelihood1+sc[idx,s2]
            row=dict(mode=mode,round1_accuracy=(likelihood1.argmax(-1)==target).float().mean().item(),round2_accuracy=(likelihood2.argmax(-1)==target).float().mean().item(),round1_locator=(s1==l1).float().mean().item(),round2_locator=(s2==l2).float().mean().item(),repeat_rate=(s1==s2).float().mean().item())
            rows.append(row);print(row,flush=True)
    Path(args.output).write_text(json.dumps(dict(config=vars(args),rows=rows),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--width',type=int,default=8);p.add_argument('--train-seed',type=int,default=11);p.add_argument('--seed',type=int,default=71231);p.add_argument('--n',type=int,default=4096);p.add_argument('--noise',type=float,default=.1);run(p.parse_args())
