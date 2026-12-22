"""Visual chain-of-thought: supervise glyph then direction-selected pointer."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from train_visual_pointer_recurrent import PointerRecurrentSender
from visual_pointer_payload_v2 import episodes
from visual_pointer_payload_eval import evaluate

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for seed in a.seeds:
        torch.manual_seed(seed);m=PointerRecurrentSender(a.width).to(a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for step in range(a.steps):
            x,_,q,d,glyph_pos,glyph_tile,dest,_,_=episodes(a.batch,seed*100000+step,a.device,a.noise,
                                                           with_candidates=False)
            idx=torch.arange(a.batch,device=a.device)
            node=(idx+step)%3
            clue=q[idx,node]
            direction=d.gather(1,node[:,None]).squeeze(1)
            goal=dest.gather(1,node[:,None]).squeeze(1)
            tile=glyph_tile.gather(1,node[:,None]).squeeze(1)
            position=glyph_pos.gather(1,node[:,None]).squeeze(1)
            glyph_locus=tile*16+position
            pointer_locus=tile*16+position+torch.where(direction==0,-1,1)
            scores,attention=m(x,clue,direction,return_attention=True)
            loss=sum(w*F.cross_entropy(scores[:,i],goal) for i,w in enumerate((.36,.6,1.0)))/1.96
            locate=(.36*F.cross_entropy(attention[:,0],glyph_locus)
                    +.6*F.cross_entropy(attention[:,1],pointer_locus)
                    +F.cross_entropy(attention[:,2],pointer_locus))/1.96
            loss=loss+a.aux*locate
            opt.zero_grad();loss.backward();opt.step()
        m.eval()
        with torch.no_grad():
            for noise in a.test_noises:
                for test_seed in a.test_seeds:
                    x,tray,q,d,glyph_pos,glyph_tile,dest,y,_=episodes(a.test_n,test_seed,a.device,noise)
                    record=dict(seed=seed,noise=noise,test_seed=test_seed,
                                parameters=sum(p.numel() for p in m.parameters()),aux_weight=a.aux)
                    for depth in range(3):
                        sender=lambda xx,qq,dd,depth=depth:m(xx,qq,dd)[:,depth].argmax(-1)
                        record[f'depth{depth+1}']=evaluate(sender,x,tray,q,d,y)['accuracy']
                    idx=torch.arange(len(x),device=x.device)
                    def oracle(xx,qq,dd):
                        node=(q-qq[:,None]).square().flatten(2).sum(-1).argmin(-1)
                        return dest[idx,node]
                    record['oracle']=evaluate(oracle,x,tray,q,d,y)['accuracy']
                    scores,attention=m(x,q[:,0],d[:,0],return_attention=True)
                    glyph_locus=glyph_tile[:,0]*16+glyph_pos[:,0]
                    pointer_locus=glyph_locus+torch.where(d[:,0]==0,-1,1)
                    record['first_attention_glyph']=(attention[:,0].argmax(-1)==glyph_locus).float().mean().item()
                    record['second_attention_pointer']=(attention[:,1].argmax(-1)==pointer_locus).float().mean().item()
                    record['third_attention_pointer']=(attention[:,2].argmax(-1)==pointer_locus).float().mean().item()
                    rows.append(record)
        torch.save(m.state_dict(),out/f'{seed}.pt')
        (out/'results.json').write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
        print('completed',seed,rows[-1],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--width',type=int,default=32)
    p.add_argument('--seeds',type=int,nargs='+',default=[211,212,213])
    p.add_argument('--steps',type=int,default=8000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--noise',type=float,default=.05);p.add_argument('--aux',type=float,default=.2)
    p.add_argument('--test-seeds',type=int,nargs='+',default=[15112731,15112732,15112733])
    p.add_argument('--test-noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--test-n',type=int,default=1024)
    run(p.parse_args())
