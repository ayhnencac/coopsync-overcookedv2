"""Strong late-fusion spatial-attention control for 64-mark visual requests."""
import argparse,json,math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from train_adaptive_64 import episodes,evaluate

class AttentionSender(nn.Module):
    def __init__(self,channels=24):
        super().__init__();c=channels
        self.conv1=nn.Sequential(nn.Conv2d(5,c,3,padding=1),nn.GELU())
        self.conv2=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.GELU())
        self.word=nn.Embedding(64,c);self.film=nn.Linear(c,2*c)
        self.key=nn.Linear(c,c);self.query=nn.Linear(c,c)
        self.pos=nn.Parameter(torch.randn(256,c)*.01)
        self.head=nn.Sequential(nn.Linear(2*c,c),nn.GELU(),nn.Linear(c,1))
    def forward(self,x,q,mode):
        n=len(x);coord=torch.linspace(-1,1,16,device=x.device)
        yy,xx=torch.meshgrid(coord,coord,indexing='ij')
        spatial=torch.stack([yy,xx])[None,None].expand(n,4,-1,-1,-1)
        z=self.conv1(torch.cat([x,spatial],2).flatten(0,1))
        w=self.word(q)[:,None].expand(n,4,-1).reshape(-1,self.word.embedding_dim)
        scale,shift=self.film(w).chunk(2,-1)
        if mode=='early':z=z*(1+scale[:,:,None,None])+shift[:,:,None,None]
        z=self.conv2(z).flatten(2).transpose(1,2)
        if mode=='late':w=w*(1+scale)+shift
        query=self.query(w)[:,None]
        key=self.key(z+self.pos[None])
        attention=(query*key).sum(-1)/math.sqrt(w.shape[-1])
        pooled=(attention.softmax(-1)[:,:,None]*z).sum(1)
        return self.head(torch.cat([pooled,w],-1)).view(n,4)

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        for mode in ['late','early']:
            torch.manual_seed(seed);m=AttentionSender(a.channels).to(a.device);opt=torch.optim.AdamW(m.parameters(),lr=.002)
            for step in range(a.steps):
                x,tray,q,loc,y=episodes(a.batch,seed*100000+step,a.device,a.noise)
                turn=(torch.arange(len(x),device=a.device)+step)%3
                cue=q.gather(1,turn[:,None]).squeeze(1);goal=loc.gather(1,turn[:,None]).squeeze(1)
                loss=F.cross_entropy(m(x,cue,mode),goal)
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                for test_seed in a.test_seeds:
                    x,tray,q,loc,y=episodes(a.test_n,test_seed,a.device,a.noise)
                    rows.append(dict(seed=seed,mode=mode,channels=a.channels,test_seed=test_seed,parameters=sum(p.numel() for p in m.parameters()),**evaluate(m,mode,x,tray,q,loc,y)))
            torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
            (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2));print(rows[-1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);p.add_argument('--steps',type=int,default=6000);p.add_argument('--channels',type=int,default=24);p.add_argument('--batch',type=int,default=64);p.add_argument('--noise',type=float,default=.1);p.add_argument('--test-seeds',type=int,nargs='+',default=[91231,91232,91233]);p.add_argument('--test-n',type=int,default=2048);run(p.parse_args())
