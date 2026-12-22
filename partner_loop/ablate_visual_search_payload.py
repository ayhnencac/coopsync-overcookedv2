"""Fresh-scene controls for the payload-essential RGB communication task."""
import argparse,json
from pathlib import Path
import torch
from train_visual_search import VisualSearchSender
from visual_search_payload import episodes
from visual_search_payload_eval import infer_locus,score_reply

@torch.no_grad()
def rollout(m,mode,x,tray,clue,target,branch_mode='adaptive',shuffle=False,blank=False):
    n=len(x);idx=torch.arange(n,device=x.device)
    def send(q):return m(x,q.roll(1,0) if shuffle else q,mode).argmax(-1)
    q1=clue[:,0];i1=send(q1);tile,p=infer_locus(tray,q1)
    s1=score_reply(x[idx,i1],tray,tile,p,blank)
    if branch_mode=='adaptive':
        branch=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
    else:branch=torch.full((n,),int(branch_mode),device=x.device,dtype=torch.long)
    q2=clue[idx,1+branch];i2=send(q2);tile2,p2=infer_locus(tray,q2)
    s2=score_reply(x[idx,i2],tray,tile2,p2,blank)
    return {'accuracy':((s1+s2).argmax(-1)==target).float().mean().item(),
            'first_group':(branch==target//2).float().mean().item()}

def run(a):
    rows=[];root=Path(a.checkpoint_dir)
    for seed in a.train_seeds:
      for mode in a.modes:
        m=VisualSearchSender().to(a.device)
        m.load_state_dict(torch.load(root/f'{seed}-{mode}.pt',map_location=a.device,weights_only=True))
        m.eval()
        for noise in a.noises:
          for test_seed in a.test_seeds:
            x,tray,clue,_,_,target,_=episodes(a.n,test_seed,a.device,noise)
            record=dict(train_seed=seed,mode=mode,noise=noise,test_seed=test_seed,
                        candidate_only=(target==0).float().mean().item())
            for name,branch,shuffle,blank in (
                ('adaptive','adaptive',False,False),
                ('fixed0',0,False,False),('fixed1',1,False,False),
                ('shuffled','adaptive',True,False),('blank','adaptive',False,True)):
                record[name]=rollout(m,mode,x,tray,clue,target,branch,shuffle,blank)['accuracy']
            rows.append(record)
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    for row in rows:print(row,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint-dir',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--train-seeds',type=int,nargs='+',default=[151,152,153])
    p.add_argument('--modes',nargs='+',default=['early','late'])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[7112731,7112732,7112733])
    p.add_argument('--noises',type=float,nargs='+',default=[.05,.08])
    p.add_argument('--n',type=int,default=1024)
    run(p.parse_args())
