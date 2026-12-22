"""Evaluate trained 64-mark senders on a three-turn, eight-candidate tree."""
import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from tree_8 import episodes,invariant_check
from train_adaptive_64 import Sender64
from train_attention_64 import AttentionSender

def scores(source,tray,query):
    n,k=tray.shape[:2]
    s=F.avg_pool2d(source.mean(2).reshape(n*4,1,16,16),2).view(n,4,64)
    t=F.avg_pool2d(tray.mean(3).reshape(n*k*4,1,16,16),2).view(n,k,4,64)
    s=s-s.mean(-1,keepdim=True);t=t-t.mean(-1,keepdim=True)
    sv=s.gather(-1,query[:,None,None].expand(-1,4,1)).squeeze(-1)
    tv=t.gather(-1,query[:,None,None,None].expand(-1,k,4,1)).squeeze(-1)
    return -(sv[:,None]-tv).square().transpose(1,2)

def evaluate(model,mode,x,tray,q,target,policy):
    n=len(x);idx=torch.arange(n,device=x.device)
    cumulative=torch.zeros(n,8,device=x.device)
    node=torch.zeros(n,dtype=torch.long,device=x.device)
    for turn in range(3):
        query=q[idx,node]
        tile=model(x,query,mode).argmax(-1)
        cumulative+=scores(x,tray,query)[idx,tile]
        if turn==0:
            left=torch.logsumexp(cumulative[:,:4],-1)
            right=torch.logsumexp(cumulative[:,4:],-1)
            group=(right>left).long()
            if policy=='fixed':group=torch.zeros_like(group)
            if policy=='oracle':group=target//4
            node=1+group
        elif turn==1:
            pair=torch.stack([torch.logsumexp(cumulative[:,2*g:2*g+2],-1) for g in range(4)],1)
            selected_group=(node-1)
            pair0=pair.gather(1,(selected_group*2)[:,None]).squeeze(1)
            pair1=pair.gather(1,(selected_group*2+1)[:,None]).squeeze(1)
            sub=(pair1>pair0).long()
            if policy=='fixed':sub=torch.zeros_like(sub)
            if policy=='oracle':sub=(target%4)//2
            node=3+2*selected_group+sub
    return dict(accuracy=(cumulative.argmax(-1)==target).float().mean().item())

def oracle_accuracy(x,tray,q,loc,target):
    n=len(x);idx=torch.arange(n,device=x.device)
    nodes=(torch.zeros_like(target),1+target//4,3+target//2)
    cumulative=torch.zeros(n,8,device=x.device)
    for node in nodes:
        query=q[idx,node];tile=loc[idx,node]
        cumulative+=scores(x,tray,query)[idx,tile]
    return (cumulative.argmax(-1)==target).float().mean().item()

def run(a):
    invariant_check(4096,a.test_seeds[0],a.device)
    rows=[]
    for test_seed in a.test_seeds:
      for noise in a.noises:
        x,tray,q,loc,target,_=episodes(a.n,test_seed,a.device,noise)
        rows.append(dict(test_seed=test_seed,noise=noise,family='control',mode='candidate_only_fixed0',policy='none',train_seed=None,accuracy=(target==0).float().mean().item()))
        rows.append(dict(test_seed=test_seed,noise=noise,family='control',mode='oracle_sender',policy='oracle',train_seed=None,accuracy=oracle_accuracy(x,tray,q,loc,target)))
        for train_seed in a.train_seeds:
          for family,mode in [('pooled','self'),('pooled','head'),('pooled','loop'),('attention','late'),('attention','early')]:
            model=(Sender64(16) if family=='pooled' else AttentionSender(24)).to(a.device)
            model.load_state_dict(torch.load(Path(a.checkpoints)/f'{train_seed}-{family}-{mode}.pt',map_location=a.device,weights_only=True));model.eval()
            with torch.no_grad():
                for policy in ('adaptive','fixed','oracle'):
                    result=evaluate(model,mode,x,tray,q,target,policy)
                    rows.append(dict(test_seed=test_seed,noise=noise,family=family,mode=mode,policy=policy,train_seed=train_seed,accuracy=result['accuracy']))
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
    from collections import defaultdict
    d=defaultdict(list)
    for r in rows:d[(r['noise'],r['family'],r['mode'],r['policy'])].append(r['accuracy'])
    for key,v in sorted(d.items()):print(key,round(sum(v)/len(v),4),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--checkpoints',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--n',type=int,default=2048)
    p.add_argument('--train-seeds',type=int,nargs='+',default=[41,42,43]);p.add_argument('--test-seeds',type=int,nargs='+',default=[812731,812732,812733])
    p.add_argument('--noises',type=float,nargs='+',default=[.1,.2])
    run(p.parse_args())
