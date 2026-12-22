"""Train a variable-depth visual pointer sender with optional hop supervision."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from visual_search_eval import tokens
from visual_pointer_chain import episodes
from visual_pointer_chain_eval import evaluate

VALID=(1,2,5,6,9,10)


class ChainSender(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.patch=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.clue=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.match=nn.Sequential(nn.Linear(width*4,64),nn.GELU(),nn.Linear(64,1))
        self.readout=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,4))

    def forward(self,x,clue,direction,depth,return_hops=False):
        n=len(x)
        raw=tokens(x)
        raw=((raw-x.mean((-1,-2))[:,:,None,:,None])/.18).reshape(n,4,16,48)
        glyph=((F.avg_pool2d(clue,4)-.5)/.3).reshape(n,48)
        p=self.patch(raw);c=self.clue(glyph)[:,None,None].expand(-1,4,16,-1)
        feat=torch.cat((p,c,(p-c).abs(),p*c),-1)
        score=self.match(feat).squeeze(-1)
        allowed=torch.full_like(score,-1e4);allowed[:,:,list(VALID)]=score[:,:,list(VALID)]
        weight=allowed.reshape(n,-1).softmax(-1).reshape(n,4,16)
        offset=torch.where(direction==0,-1,1)
        pointer_pos=(torch.arange(16,device=x.device)[None,:]+offset[:,None]).clamp(0,15)
        neighbor=raw.gather(2,pointer_pos[:,None,:,None].expand(-1,4,-1,48))
        first_patch=(weight[...,None]*neighbor).sum((1,2))
        first_logits=self.readout(first_patch)
        first_probs=first_logits.softmax(-1)
        second_patch=(first_probs[...,None]*raw[:,:,15]).sum(1)
        second_logits=self.readout(second_patch)
        final=torch.where((depth==1)[:,None],first_logits,second_logits)
        return (final,first_logits,second_logits) if return_hops else final


def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        torch.manual_seed(seed);m=ChainSender().to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,d,h,_,_,first,dest,_,_=episodes(a.batch,seed*100000+step,a.device,
                                                   a.noise,with_candidates=False)
            idx=torch.arange(a.batch,device=a.device);node=(idx+step)%3
            clue=q[idx,node];direction=d[idx,node];depth=h[idx,node]
            goal=dest[idx,node];first_goal=first[idx,node]
            final,first_logits,second_logits=m(x,clue,direction,depth,True)
            loss=F.cross_entropy(final,goal)+a.aux*F.cross_entropy(first_logits,first_goal)
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            for noise in a.test_noises:
                for test_seed in a.test_seeds:
                    x,tray,q,d,h,_,_,first,dest,y,_=episodes(a.test_n,test_seed,a.device,noise)
                    sender=lambda xx,qq,dd,hh:m(xx,qq,dd,hh).argmax(-1)
                    idx=torch.arange(len(x),device=x.device)
                    def oracle(xx,qq,dd,hh):
                        node=(q-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
                        return dest[idx,node]
                    normal=evaluate(sender,x,tray,q,d,h,y)
                    wrong_direction=evaluate(sender,x,tray,q,d,h,y,wrong_direction=True)
                    wrong_depth=evaluate(sender,x,tray,q,d,h,y,wrong_depth=True)
                    blank=evaluate(sender,x,tray,q,d,h,y,blank=True)
                    rows.append(dict(seed=seed,noise=noise,test_seed=test_seed,
                                     parameters=sum(p.numel() for p in m.parameters()),aux=a.aux,
                                     accuracy=normal['accuracy'],first_group=normal['first_group'],
                                     wrong_direction=wrong_direction['accuracy'],
                                     wrong_depth=wrong_depth['accuracy'],
                                     blank_reply=blank['accuracy'],
                                     oracle=evaluate(oracle,x,tray,q,d,h,y)['accuracy']))
        torch.save(m.state_dict(),out/f'{seed}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print('completed',seed,rows[-1],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--seeds',type=int,nargs='+',default=[271,272,273])
    p.add_argument('--steps',type=int,default=6000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05);p.add_argument('--aux',type=float,default=.2)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[19112731,19112732,19112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
