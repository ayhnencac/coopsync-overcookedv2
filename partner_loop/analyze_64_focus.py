"""Query-aware receiver that compares the requested local visual mark."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from train_adaptive_64 import Sender64,episodes

def focused_scores(source,tray,query):
    n=len(source)
    s=F.avg_pool2d(source.mean(2).reshape(n*4,1,16,16),2).view(n,4,64)
    t=F.avg_pool2d(tray.mean(3).reshape(n*16,1,16,16),2).view(n,4,4,64)
    s=s-s.mean(-1,keepdim=True);t=t-t.mean(-1,keepdim=True)
    sv=s.gather(-1,query[:,None,None].expand(-1,4,1)).squeeze(-1)
    tv=t.gather(-1,query[:,None,None,None].expand(-1,4,4,1)).squeeze(-1)
    return -(sv[:,None]-tv).square().transpose(1,2)

def run(a):
    rows=[]
    for noise in a.noises:
        x,tray,q,loc,target=episodes(a.n,a.seed,a.device,noise);idx=torch.arange(len(x),device=a.device)
        s1=focused_scores(x,tray,q[:,0]);branch=target//2
        s2=focused_scores(x,tray,q[idx,1+branch])
        oracle=(s1[idx,loc[:,0]]+s2[idx,loc[idx,1+branch]]).argmax(-1)
        rows.append(dict(noise=noise,width=None,mode='oracle',condition='oracle',accuracy=(oracle==target).float().mean().item()))
        for width,path in [(16,a.width16),(64,a.width64)]:
            for mode in ['self','head','loop']:
                m=Sender64(width).to(a.device);m.load_state_dict(torch.load(Path(path)/f'{a.train_seed}-{mode}.pt',map_location=a.device,weights_only=True));m.eval()
                with torch.no_grad():
                    for condition,cue in [('normal',q[:,0]),('first_cue_shuffled',q[:,0].roll(1))]:
                        first=m(x,cue,mode).argmax(-1);likelihood=s1[idx,first]
                        group=(torch.logsumexp(likelihood[:,2:],-1)>torch.logsumexp(likelihood[:,:2],-1)).long()
                        for policy,branch in [('adaptive',group),('fixed',torch.zeros_like(group)),('oracle',target//2)]:
                            second_q=q[idx,1+branch]
                            second=m(x,second_q,mode).argmax(-1)
                            sc2=focused_scores(x,tray,second_q)
                            pred=(likelihood+sc2[idx,second]).argmax(-1)
                            rows.append(dict(noise=noise,width=width,mode=mode,condition=condition,policy=policy,accuracy=(pred==target).float().mean().item(),group_accuracy=(group==target//2).float().mean().item(),first_locator=(first==loc[:,0]).float().mean().item(),second_locator=(second==loc[idx,1+branch]).float().mean().item()))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    for r in rows:print(r,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--width16',required=True);p.add_argument('--width64',required=True);p.add_argument('--train-seed',type=int,default=11);p.add_argument('--seed',type=int,default=192731);p.add_argument('--n',type=int,default=2048);p.add_argument('--noises',type=float,nargs='+',default=[.1,.15,.2]);run(p.parse_args())
