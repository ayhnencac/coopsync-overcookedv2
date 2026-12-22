"""Learned query-state loop over RGB tokens for the pointer-chain game."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from visual_search_eval import tokens
from visual_pointer_chain import episodes
from visual_pointer_chain_eval import evaluate


class ChainLoopSender(nn.Module):
    def __init__(self,width=64,heads=4):
        super().__init__()
        self.patch=nn.Sequential(nn.Linear(48,96),nn.GELU(),nn.Linear(96,width))
        self.clue=nn.Sequential(nn.Linear(48,96),nn.GELU(),nn.Linear(96,width))
        self.mix=nn.Sequential(nn.Linear(width*4,width),nn.GELU(),nn.Linear(width,width))
        self.position=nn.Embedding(64,width)
        self.direction=nn.Embedding(2,width)
        self.depth=nn.Embedding(2,width)
        self.query=nn.Parameter(torch.zeros(width))
        self.attention=nn.MultiheadAttention(width,heads,batch_first=True)
        self.update=nn.GRUCell(width,width)
        self.norm=nn.LayerNorm(width)
        self.answer=nn.Linear(width,4)

    def forward(self,x,clue,direction,depth,return_attention=False,passes=3):
        n=len(x)
        raw=tokens(x)
        raw=((raw-x.mean((-1,-2))[:,:,None,:,None])/.18).reshape(n,64,48)
        glyph=((F.avg_pool2d(clue,4)-.5)/.3).reshape(n,48)
        p=self.patch(raw);c=self.clue(glyph)[:,None].expand(-1,64,-1)
        visual=self.norm(self.mix(torch.cat((p,c,(p-c).abs(),p*c),-1))+
                         self.position(torch.arange(64,device=x.device))[None])
        query=(self.query+self.direction(direction)+self.depth(depth-1)).expand(n,-1)
        scores=[];attn=[]
        for _ in range(passes):
            context,weight=self.attention(query[:,None],visual,visual,need_weights=True)
            query=self.update(context[:,0],query)
            scores.append(self.answer(query))
            attn.append(weight[:,0])
        result=torch.stack(scores,1)
        return (result,torch.stack(attn,1)) if return_attention else result


def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        torch.manual_seed(seed);m=ChainLoopSender(a.width).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        for step in range(a.steps):
            x,_,q,d,h,pos,tile,first,dest,_,_=episodes(a.batch,seed*100000+step,
                                                        a.device,a.noise,False,
                                                        glyph_parity=a.glyph_parity,
                                                        glyph_popcount_parity=a.glyph_popcount_parity)
            idx=torch.arange(a.batch,device=a.device);node=(idx+step)%3
            clue=q[idx,node];direction=d[idx,node];depth=h[idx,node]
            goal=dest[idx,node];first_goal=first[idx,node]
            glyph_locus=tile[idx,node]*16+pos[idx,node]
            pointer_locus=glyph_locus+torch.where(direction==0,-1,1)
            second_locus=first_goal*16+15
            scores,attention=m(x,clue,direction,depth,True)
            loss=F.cross_entropy(scores[:,2],goal)
            loss+=a.deep_supervision*(F.cross_entropy(scores[:,1],first_goal)+
                                      F.cross_entropy(scores[:,0],first_goal))
            if a.aux:
                third_locus=torch.where(depth==2,second_locus,pointer_locus)
                if a.shuffle_attention_targets:
                    # Same auxiliary loss and target marginals, but scene-to-label
                    # correspondence is broken as a causal control.
                    glyph_locus=glyph_locus[torch.randperm(a.batch,device=a.device)]
                    pointer_locus=pointer_locus[torch.randperm(a.batch,device=a.device)]
                    third_locus=third_locus[torch.randperm(a.batch,device=a.device)]
                if a.attention_label_noise:
                    # Preserve the marginal label distribution while corrupting
                    # a controlled fraction of scene-to-location associations.
                    loci=[glyph_locus,pointer_locus,third_locus]
                    for j,locus in enumerate(loci):
                        mask=torch.rand(a.batch,device=a.device)<a.attention_label_noise
                        shuffled=locus[torch.randperm(a.batch,device=a.device)]
                        loci[j]=torch.where(mask,shuffled,locus)
                    glyph_locus,pointer_locus,third_locus=loci
                locate=(F.nll_loss((attention[:,0]+1e-8).log(),glyph_locus)+
                        F.nll_loss((attention[:,1]+1e-8).log(),pointer_locus)+
                        F.nll_loss((attention[:,2]+1e-8).log(),third_locus))/3
                loss+=a.aux*locate
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            for noise in a.test_noises:
                for test_seed in a.test_seeds:
                    x,tray,q,d,h,pos,tile,first,dest,y,_=episodes(a.test_n,test_seed,a.device,noise)
                    sender=lambda xx,qq,dd,hh:m(xx,qq,dd,hh)[:,2].argmax(-1)
                    score=evaluate(sender,x,tray,q,d,h,y)
                    idx=torch.arange(len(x),device=x.device)
                    def oracle(xx,qq,dd,hh):
                        node=(q-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
                        return dest[idx,node]
                    rows.append(dict(seed=seed,noise=noise,test_seed=test_seed,
                                     parameters=sum(p.numel() for p in m.parameters()),
                                     aux=a.aux,deep_supervision=a.deep_supervision,
                                     accuracy=score['accuracy'],
                                     wrong_direction=evaluate(sender,x,tray,q,d,h,y,wrong_direction=True)['accuracy'],
                                     wrong_depth=evaluate(sender,x,tray,q,d,h,y,wrong_depth=True)['accuracy'],
                                     blank_reply=evaluate(sender,x,tray,q,d,h,y,blank=True)['accuracy'],
                                     oracle=evaluate(oracle,x,tray,q,d,h,y)['accuracy']))
        torch.save(m.state_dict(),out/f'{seed}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print('completed',seed,rows[-1],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--width',type=int,default=64)
    p.add_argument('--seeds',type=int,nargs='+',default=[281,282,283])
    p.add_argument('--steps',type=int,default=8000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05);p.add_argument('--aux',type=float,default=.0)
    p.add_argument('--glyph-parity',type=int,choices=[0,1])
    p.add_argument('--glyph-popcount-parity',type=int,choices=[0,1])
    p.add_argument('--shuffle-attention-targets',action='store_true')
    p.add_argument('--attention-label-noise',type=float,default=0.)
    p.add_argument('--deep-supervision',type=float,default=.0)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[19112731,19112732,19112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--test-n',type=int,default=1024)
    a=p.parse_args()
    if not 0<=a.attention_label_noise<=1:raise ValueError('attention-label-noise must be in [0,1]')
    run(a)
