"""Image-only receiver for the eight-candidate RGB relay."""
import torch
from torch.nn import functional as F
from visual_search_eval import tokens

def candidate_tokens(tray):
    n,k=len(tray),tray.shape[1]
    return tray.reshape(n,k,4,3,4,4,4,4).permute(0,1,2,4,6,3,5,7).reshape(n,k,4,16,3,16)

def infer_locus(tray,clue):
    n=len(tray);t=candidate_tokens(tray)
    residual=(t-tray.mean((-1,-2))[:,:,:,None,:,None])/.18
    glyph=((F.avg_pool2d(clue,4)-.5)/.3).reshape(n,3,16)
    mismatch=(residual-glyph[:,None,None,None]).square().mean((-1,-2)).mean(1)
    # Query glyphs occupy the left patch of one of eight disjoint patch pairs.
    locus=mismatch[:,:,::2].reshape(n,-1).argmin(-1)
    return locus//8,(locus%8)*2

def score_reply(crop,tray,tile,position,blank=False):
    n=len(crop);idx=torch.arange(n,device=crop.device)
    source=tokens(crop[:,None].expand(-1,4,-1,-1,-1))[:,0]
    cand=candidate_tokens(tray)[idx,:,tile]
    attr=position+1
    observed=source[idx,attr,:,0]-crop.mean((-1,-2))
    if blank:observed=torch.zeros_like(observed)
    candidate=cand[idx,:,attr,:,0]-tray[idx,:,tile].mean((-1,-2))
    return -((observed.mean(-1)>0)[:,None]!=(candidate.mean(-1)>0)).float()

@torch.no_grad()
def evaluate(sender,x,tray,clue,target,blank=False):
    n=len(x);idx=torch.arange(n,device=x.device);scores=torch.zeros(n,8,device=x.device)
    visited=[]
    for turn in range(3):
        if turn==0:node=torch.zeros(n,dtype=torch.long,device=x.device)
        elif turn==1:
            group=(torch.logsumexp(scores[:,4:],-1)>torch.logsumexp(scores[:,:4],-1)).long()
            node=1+group
        else:
            group=(torch.logsumexp(scores[:,4:],-1)>torch.logsumexp(scores[:,:4],-1)).long()
            within=torch.stack([torch.logsumexp(scores[:,2:4],-1)>torch.logsumexp(scores[:,:2],-1),
                                torch.logsumexp(scores[:,6:8],-1)>torch.logsumexp(scores[:,4:6],-1)],1)
            pair=within[idx,group].long()
            node=3+2*group+pair
        q=clue[idx,node]
        selected=sender(x,q)
        tile,pos=infer_locus(tray,q)
        scores+=score_reply(x[idx,selected],tray,tile,pos,blank)
        visited.append(node)
    return {'accuracy':(scores.argmax(-1)==target).float().mean().item(),
            'first_group':(visited[1]-1==target//4).float().mean().item(),
            'second_path':(visited[2]==3+2*(target//4)+(target%4)//2).float().mean().item()}
