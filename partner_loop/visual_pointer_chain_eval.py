"""Receiver reads candidate-derived pointer and returned RGB attribute pixels."""
import torch
from torch.nn import functional as F
from visual_search_eval import tokens,candidate_tokens

VALID=torch.tensor([1,2,5,6,9,10])

def infer_locus(tray,clue):
    n=len(tray);t=candidate_tokens(tray)
    residual=(t-tray.mean((-1,-2))[:,:,:,None,:,None])/.18
    glyph=((F.avg_pool2d(clue,4)-.5)/.3).reshape(n,3,16)
    mismatch=(residual-glyph[:,None,None,None]).square().mean((-1,-2)).mean(1)
    possible=VALID.to(tray.device)
    choice=mismatch[:,:,possible].reshape(n,-1).argmin(-1)
    return choice//6,possible[choice%6]

def infer_destination(tray,tile,glyph_pos,direction):
    n=len(tray);idx=torch.arange(n,device=tray.device)
    ptr_pos=glyph_pos+torch.where(direction==0,-1,1)
    t=candidate_tokens(tray)[idx,:,tile]
    ptr=t[idx,:,ptr_pos]-tray[idx,:,tile].mean((-1,-2))[...,None]
    low=(ptr[...,:8].mean((-1,-2,-3))>0).long()
    high=(ptr[...,8:].mean((-1,-2,-3))>0).long()
    return low+2*high

def follow_second_pointer(tray,first):
    n=len(tray);idx=torch.arange(n,device=tray.device)
    t=candidate_tokens(tray)[idx,:,first,15]
    patch=t-tray[idx,:,first].mean((-1,-2))[...,None]
    low=(patch[...,:8].mean((-1,-2,-3))>0).long()
    high=(patch[...,8:].mean((-1,-2,-3))>0).long()
    return low+2*high

def score_reply(crop,tray,dest,node,blank=False):
    n=len(crop);idx=torch.arange(n,device=crop.device)
    source=tokens(crop[:,None].expand(-1,4,-1,-1,-1))[:,0]
    cand=candidate_tokens(tray)[idx,:,dest]
    attr=12+node
    observed=source[idx,attr,:,0]-crop.mean((-1,-2))
    if blank:observed=torch.zeros_like(observed)
    candidate=cand[idx,:,attr,:,0]-tray[idx,:,dest].mean((-1,-2))
    return -((observed.mean(-1)>0)[:,None]!=(candidate.mean(-1)>0)).float()

@torch.no_grad()
def evaluate(sender,x,tray,clue,direction,depth,target,blank=False,
             wrong_direction=False,wrong_depth=False,second_policy='adaptive'):
    n=len(x);idx=torch.arange(n,device=x.device)
    scores=torch.zeros(n,4,device=x.device)
    group=torch.zeros(n,dtype=torch.long,device=x.device)
    for turn in range(2):
        if turn==0:node=torch.zeros(n,dtype=torch.long,device=x.device)
        else:
            group=(torch.logsumexp(scores[:,2:],-1)>torch.logsumexp(scores[:,:2],-1)).long()
            if second_policy=='adaptive':node=1+group
            elif second_policy=='fixed0':node=torch.ones_like(group)
            elif second_policy=='fixed1':node=torch.full_like(group,2)
            else:raise ValueError(second_policy)
        q=clue[idx,node];d=direction[idx,node];h=depth[idx,node]
        selected=sender(x,q,1-d if wrong_direction else d,3-h if wrong_depth else h)
        tile,pos=infer_locus(tray,q)
        first=infer_destination(tray,tile,pos,d)
        second=follow_second_pointer(tray,first)
        dest=torch.where(h==1,first,second)
        scores+=score_reply(x[idx,selected],tray,dest,node,blank)
    return {'accuracy':(scores.argmax(-1)==target).float().mean().item(),
            'first_group':(group==target//2).float().mean().item()}
