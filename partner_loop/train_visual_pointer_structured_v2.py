"""Learn RGB clue matching and pointer decoding for a text+image request."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from visual_search_eval import tokens
from visual_pointer_payload_v2 import episodes
from visual_pointer_payload_eval import evaluate

VALID=(1,2,5,6,9,10)

class PointerSender(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.patch=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.clue=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.match=nn.Sequential(nn.Linear(width*4,64),nn.GELU(),nn.Linear(64,1))
        self.readout=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,4))
    def forward(self,x,clue,direction):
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
        pointer=(weight[...,None]*neighbor).sum((1,2))
        return self.readout(pointer)

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        torch.manual_seed(seed);m=PointerSender().to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,d,_,_,dest,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,
                                         with_candidates=False)
            node=(torch.arange(a.batch,device=a.device)+step)%3
            clue=q[torch.arange(a.batch,device=a.device),node]
            direction=d.gather(1,node[:,None]).squeeze(1)
            if a.ignore_direction:direction=torch.zeros_like(direction)
            goal=dest.gather(1,node[:,None]).squeeze(1)
            loss=F.cross_entropy(m(x,clue,direction),goal)
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            for noise in a.test_noises:
                for test_seed in a.test_seeds:
                    x,tray,q,d,pos,tile,dest,y,_=episodes(a.test_n,test_seed,a.device,noise)
                    sender=lambda xx,qq,dd:m(xx,qq,torch.zeros_like(dd) if a.ignore_direction else dd).argmax(-1)
                    normal=evaluate(sender,x,tray,q,d,y)
                    wrong=evaluate(sender,x,tray,q,d,y,wrong_direction=True)
                    blank=evaluate(sender,x,tray,q,d,y,blank=True)
                    idx=torch.arange(len(x),device=x.device)
                    def oracle(xx,qq,dd):
                        node=(q-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
                        return dest[idx,node]
                    ceiling=evaluate(oracle,x,tray,q,d,y)
                    rows.append(dict(seed=seed,noise=noise,test_seed=test_seed,
                                     parameters=sum(p.numel() for p in m.parameters()),ignore_direction=a.ignore_direction,
                                     accuracy=normal['accuracy'],first_group=normal['first_group'],
                                     wrong_direction=wrong['accuracy'],blank_reply=blank['accuracy'],
                                     oracle=ceiling['accuracy'],candidate_only=(y==0).float().mean().item()))
        torch.save(m.state_dict(),out/f'{seed}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print('completed',seed,rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--seeds',type=int,nargs='+',default=[241,242,243])
    p.add_argument('--ignore-direction',action='store_true')
    p.add_argument('--steps',type=int,default=4000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[18112731,18112732,18112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
