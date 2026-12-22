"""Weight-tied, partner-conditioned vision recurrence on 64-mark RGB scenes."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from train_adaptive_64 import episodes,evaluate

class RecurrentSender64(nn.Module):
    def __init__(self,width=16,depth=2):
        super().__init__();self.depth=depth
        self.prelude=nn.Sequential(nn.Conv2d(5,24,3,padding=1),nn.GELU())
        self.body=nn.Sequential(nn.GroupNorm(4,24),nn.Conv2d(24,24,3,padding=1),nn.GELU(),nn.Conv2d(24,24,3,padding=1))
        self.coda=nn.Sequential(nn.GELU(),nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(96,width),nn.GELU())
        self.words=nn.Embedding(64,24);self.film=nn.Linear(24,48)
        nn.init.zeros_(self.film.weight);nn.init.zeros_(self.film.bias)
        self.head=nn.Sequential(nn.Linear(width+24,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,x,query,mode):
        n=len(x);coord=torch.linspace(-1,1,x.shape[-1],device=x.device)
        yy,xx=torch.meshgrid(coord,coord,indexing='ij')
        spatial=torch.stack([yy,xx])[None,None].expand(n,4,-1,-1,-1)
        z=self.prelude(torch.cat([x,spatial],2).flatten(0,1))
        w=self.words(query)[:,None].expand(n,4,24).reshape(-1,24)
        scale,shift=self.film(w).chunk(2,-1)
        for _ in range(self.depth):
            v=z*(1+scale[:,:,None,None])+shift[:,:,None,None] if mode=='recurrent' else z
            z=z+.2*self.body(v)
        h=self.coda(z)
        if mode=='late':w=w*(1+scale)+shift
        return self.head(torch.cat([h,w],-1)).view(n,4)

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        for mode in ['late','recurrent']:
            torch.manual_seed(seed);m=RecurrentSender64(a.width,a.depth).to(a.device);opt=torch.optim.AdamW(m.parameters(),lr=.002)
            for step in range(a.steps):
                x,tray,q,loc,y=episodes(a.batch,seed*100000+step,a.device,a.noise)
                turn=(torch.arange(len(x),device=a.device)+step)%3
                cue=q.gather(1,turn[:,None]).squeeze(1);goal=loc.gather(1,turn[:,None]).squeeze(1)
                loss=F.cross_entropy(m(x,cue,mode),goal)
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for test_seed in a.test_seeds:
                    x,tray,q,loc,y=episodes(a.test_n,test_seed,a.device,a.noise)
                    rows.append(dict(seed=seed,mode=mode,depth=a.depth,width=a.width,test_seed=test_seed,parameters=sum(p.numel() for p in m.parameters()),**evaluate(m,mode,x,tray,q,loc,y)))
            torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
            (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2));print(rows[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--seeds',type=int,nargs='+',default=[11]);p.add_argument('--steps',type=int,default=6000);p.add_argument('--width',type=int,default=16);p.add_argument('--depth',type=int,default=2);p.add_argument('--batch',type=int,default=64);p.add_argument('--noise',type=float,default=.1);p.add_argument('--test-seeds',type=int,nargs='+',default=[91231,91232,91233]);p.add_argument('--test-n',type=int,default=2048);run(p.parse_args())
