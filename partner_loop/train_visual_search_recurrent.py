"""AdaLoop-inspired shared visual body for coordinate-free RGB requests."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from visual_search_payload import episodes
from visual_search_eval import tokens
from visual_search_payload_eval import infer_locus,score_reply

class RecurrentSender(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.patch=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.clue=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,width),nn.GELU())
        self.body=nn.Sequential(nn.Linear(width*2,64),nn.GELU(),nn.Linear(64,width))
        self.match=nn.Sequential(nn.Linear(width*4,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x,clue,mode):
        n=len(x)
        raw=tokens(x)
        raw=((raw-x.mean((-1,-2))[:,:,None,:,None])/.18).reshape(n,4,16,48)
        glyph=((F.avg_pool2d(clue,4)-.5)/.3).reshape(n,48)
        state=self.patch(raw)
        q=self.clue(glyph)[:,None,None].expand(-1,4,16,-1)
        feedback=q if mode=='early' else torch.zeros_like(q)
        outputs=[]
        for _ in range(3):
            state=state+.5*self.body(torch.cat((state,feedback),-1))
            features=torch.cat((state,q,(state-q).abs(),state*q),-1)
            outputs.append(self.match(features).squeeze(-1).logsumexp(-1))
        return torch.stack(outputs,1)

@torch.no_grad()
def evaluate(m,mode,x,tray,clue,target,depth):
    idx=torch.arange(len(x),device=x.device)
    s1=m(x,clue[:,0],mode)[:,depth].argmax(-1)
    tile1,p1=infer_locus(tray,clue[:,0])
    r1=score_reply(x[idx,s1],tray,tile1,p1)
    group=(torch.logsumexp(r1[:,2:],-1)>torch.logsumexp(r1[:,:2],-1)).long()
    q2=clue[idx,1+group]
    s2=m(x,q2,mode)[:,depth].argmax(-1)
    tile2,p2=infer_locus(tray,q2)
    r2=score_reply(x[idx,s2],tray,tile2,p2)
    return ((r1+r2).argmax(-1)==target).float().mean().item()

@torch.no_grad()
def adaptive_depth(m,mode,x,tray,clue,target):
    idx=torch.arange(len(x),device=x.device)
    def choose(q):
        guesses=m(x,q,mode).argmax(-1)
        stable=guesses[:,1].eq(guesses[:,0])
        depth=torch.where(stable,torch.ones_like(guesses[:,0]),torch.full_like(guesses[:,0],2))
        return guesses.gather(1,depth[:,None]).squeeze(1),depth
    s1,d1=choose(clue[:,0]);tile1,p1=infer_locus(tray,clue[:,0]);r1=score_reply(x[idx,s1],tray,tile1,p1)
    group=(torch.logsumexp(r1[:,2:],-1)>torch.logsumexp(r1[:,:2],-1)).long()
    q2=clue[idx,1+group];s2,d2=choose(q2);tile2,p2=infer_locus(tray,q2)
    r2=score_reply(x[idx,s2],tray,tile2,p2)
    return {'accuracy':((r1+r2).argmax(-1)==target).float().mean().item(),
            'mean_depth':((d1.float()+d2.float())*.5+1).mean().item(),
            'stop_at_two':torch.cat((d1,d2)).eq(1).float().mean().item()}

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        for mode in ('late','early'):
            torch.manual_seed(seed)
            m=RecurrentSender(a.width).to(a.device)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            for step in range(a.steps):
                x,_,clue,_,loc,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,
                                           with_candidates=False)
                turn=(torch.arange(a.batch,device=a.device)+step)%3
                q=clue[torch.arange(a.batch,device=a.device),turn]
                target=loc.gather(1,turn[:,None]).squeeze(1)
                scores=m(x,q,mode)
                loss=sum(w*F.cross_entropy(scores[:,i],target) for i,w in enumerate((.36,.6,1.0)))/1.96
                opt.zero_grad();loss.backward();opt.step()
            m.eval()
            with torch.no_grad():
                for noise in a.test_noises:
                    for test_seed in a.test_seeds:
                        x,tray,clue,_,_,target,_=episodes(a.test_n,test_seed,a.device,noise)
                        row=dict(train_seed=seed,mode=mode,noise=noise,test_seed=test_seed,
                                 parameters=sum(p.numel() for p in m.parameters()),
                                 depth1=evaluate(m,mode,x,tray,clue,target,0),
                                 depth2=evaluate(m,mode,x,tray,clue,target,1),
                                 depth3=evaluate(m,mode,x,tray,clue,target,2),
                                 **adaptive_depth(m,mode,x,tray,clue,target))
                        rows.append(row)
            torch.save(m.state_dict(),out/f'{seed}-{mode}.pt')
            (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
            print('completed',seed,mode,rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--seeds',type=int,nargs='+',default=[141,142,143])
    p.add_argument('--steps',type=int,default=2500)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[4112731,4112732,4112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
