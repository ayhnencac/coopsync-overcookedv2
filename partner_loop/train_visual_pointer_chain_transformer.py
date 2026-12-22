"""Full spatial-token Transformer baseline for the RGB+text pointer chain."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from visual_search_eval import tokens
from visual_pointer_chain import episodes
from visual_pointer_chain_eval import evaluate


class ChainTransformerSender(nn.Module):
    def __init__(self,width=64,layers=3,heads=4):
        super().__init__()
        self.patch=nn.Sequential(nn.Linear(48,96),nn.GELU(),nn.Linear(96,width))
        self.clue=nn.Sequential(nn.Linear(48,96),nn.GELU(),nn.Linear(96,width))
        self.mix=nn.Sequential(nn.Linear(width*4,width),nn.GELU(),nn.Linear(width,width))
        self.position=nn.Embedding(65,width)
        self.direction=nn.Embedding(2,width)
        self.depth=nn.Embedding(2,width)
        self.cls=nn.Parameter(torch.zeros(width))
        block=nn.TransformerEncoderLayer(d_model=width,nhead=heads,
                                         dim_feedforward=width*2,dropout=0,
                                         activation='gelu',batch_first=True,
                                         norm_first=True)
        self.body=nn.TransformerEncoder(block,num_layers=layers,enable_nested_tensor=False)
        self.answer=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4))

    def forward(self,x,clue,direction,depth):
        n=len(x)
        raw=tokens(x)
        raw=((raw-x.mean((-1,-2))[:,:,None,:,None])/.18).reshape(n,64,48)
        glyph=((F.avg_pool2d(clue,4)-.5)/.3).reshape(n,48)
        p=self.patch(raw);c=self.clue(glyph)[:,None].expand(-1,64,-1)
        visual=self.mix(torch.cat((p,c,(p-c).abs(),p*c),-1))
        query=(self.cls+self.clue(glyph)+self.direction(direction)+
               self.depth(depth-1))[:,None]
        z=torch.cat((query,visual),1)+self.position(torch.arange(65,device=x.device))[None]
        return self.answer(self.body(z)[:,0])


def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        torch.manual_seed(seed);m=ChainTransformerSender(a.width,a.layers).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=a.lr)
        for step in range(a.steps):
            x,_,q,d,h,_,_,_,dest,_,_=episodes(a.batch,seed*100000+step,a.device,
                                               a.noise,False)
            idx=torch.arange(a.batch,device=a.device);node=(idx+step)%3
            loss=F.cross_entropy(m(x,q[idx,node],d[idx,node],h[idx,node]),dest[idx,node])
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            for noise in a.test_noises:
                for test_seed in a.test_seeds:
                    x,tray,q,d,h,_,_,_,dest,y,_=episodes(a.test_n,test_seed,a.device,noise)
                    sender=lambda xx,qq,dd,hh:m(xx,qq,dd,hh).argmax(-1)
                    idx=torch.arange(len(x),device=x.device)
                    def oracle(xx,qq,dd,hh):
                        node=(q-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
                        return dest[idx,node]
                    rows.append(dict(seed=seed,noise=noise,test_seed=test_seed,
                                     parameters=sum(p.numel() for p in m.parameters()),
                                     layers=a.layers,steps=a.steps,
                                     accuracy=evaluate(sender,x,tray,q,d,h,y)['accuracy'],
                                     wrong_direction=evaluate(sender,x,tray,q,d,h,y,wrong_direction=True)['accuracy'],
                                     wrong_depth=evaluate(sender,x,tray,q,d,h,y,wrong_depth=True)['accuracy'],
                                     oracle=evaluate(oracle,x,tray,q,d,h,y)['accuracy']))
        torch.save(m.state_dict(),out/f'{seed}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print('completed',seed,rows[-1],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--width',type=int,default=64)
    p.add_argument('--layers',type=int,default=3);p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--seeds',type=int,nargs='+',default=[281,282,283])
    p.add_argument('--steps',type=int,default=4000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[19112731,19112732,19112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
