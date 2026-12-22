"""Shared-body visual reasoning for RGB glyph + text-direction requests."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from visual_search_eval import tokens
from visual_pointer_payload_v2 import episodes
from visual_pointer_payload_eval import evaluate

class PointerRecurrentSender(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.patch=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.clue=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.mix=nn.Sequential(nn.Linear(width*4,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.direction=nn.Embedding(2,8)
        self.body=nn.Sequential(nn.Conv2d(width+8,width,3,padding=1),nn.GELU(),
                                nn.Conv2d(width,width,3,padding=1))
        self.attn=nn.Linear(width,1)
        self.value=nn.Linear(width,4)
    def forward(self,x,clue,direction,return_attention=False):
        n=len(x)
        raw=tokens(x)
        raw=((raw-x.mean((-1,-2))[:,:,None,:,None])/.18).reshape(n,4,16,48)
        glyph=((F.avg_pool2d(clue,4)-.5)/.3).reshape(n,48)
        p=self.patch(raw);q=self.clue(glyph)[:,None,None].expand(-1,4,16,-1)
        feat=torch.cat((p,q,(p-q).abs(),p*q),-1)
        h=self.mix(feat).reshape(n*4,4,4,-1).permute(0,3,1,2)
        d=self.direction(direction)[:,None].expand(-1,4,-1).reshape(n*4,8,1,1).expand(-1,-1,4,4)
        outputs=[];attention_logits=[]
        for _ in range(3):
            h=h+.5*self.body(torch.cat((h,d),1))
            z=h.permute(0,2,3,1).reshape(n,64,-1)
            logits=self.attn(z).squeeze(-1)
            attention_logits.append(logits)
            weights=logits.softmax(-1)
            outputs.append((weights[...,None]*self.value(z)).sum(1))
        scores=torch.stack(outputs,1)
        return (scores,torch.stack(attention_logits,1)) if return_attention else scores

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        torch.manual_seed(seed);m=PointerRecurrentSender(a.width).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,d,_,_,dest,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,
                                         with_candidates=False)
            node=(torch.arange(a.batch,device=a.device)+step)%3
            clue=q[torch.arange(a.batch,device=a.device),node]
            direction=d.gather(1,node[:,None]).squeeze(1)
            goal=dest.gather(1,node[:,None]).squeeze(1)
            logits=m(x,clue,direction)
            loss=sum(w*F.cross_entropy(logits[:,i],goal) for i,w in enumerate((.36,.6,1.0)))/1.96
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            for noise in a.test_noises:
                for test_seed in a.test_seeds:
                    x,tray,q,d,_,_,dest,y,_=episodes(a.test_n,test_seed,a.device,noise)
                    record=dict(seed=seed,noise=noise,test_seed=test_seed,
                                parameters=sum(p.numel() for p in m.parameters()))
                    for depth in range(3):
                        sender=lambda xx,qq,dd,depth=depth:m(xx,qq,dd)[:,depth].argmax(-1)
                        record[f'depth{depth+1}']=evaluate(sender,x,tray,q,d,y)['accuracy']
                    idx=torch.arange(len(x),device=x.device)
                    def oracle(xx,qq,dd):
                        node=(q-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
                        return dest[idx,node]
                    record['oracle']=evaluate(oracle,x,tray,q,d,y)['accuracy']
                    record['blank_reply']=evaluate(sender,x,tray,q,d,y,blank=True)['accuracy']
                    rows.append(record)
        torch.save(m.state_dict(),out/f'{seed}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print('completed',seed,rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--width',type=int,default=32)
    p.add_argument('--seeds',type=int,nargs='+',default=[191,192,193])
    p.add_argument('--steps',type=int,default=6000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[13112731,13112732,13112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
