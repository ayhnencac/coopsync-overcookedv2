"""Image-only receiver for the payload-essential visual request game."""
import torch
from torch.nn import functional as F
from visual_search_eval import tokens,candidate_tokens

def infer_locus(tray,clue):
    n=len(tray)
    t=candidate_tokens(tray)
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
    sbits=observed.mean(-1)>0
    cbits=candidate.mean(-1)>0
    return -(sbits[:,None]!=cbits).float()

@torch.no_grad()
def evaluate(sender,source,tray,clue,target,blank=False):
    n=len(source);idx=torch.arange(n,device=source.device)
    q=clue[:,0]
    first=sender(source,q)
    tile,pos=infer_locus(tray,q)
    s1=score_reply(source[idx,first],tray,tile,pos,blank)
    group=(torch.logsumexp(s1[:,2:],-1)>torch.logsumexp(s1[:,:2],-1)).long()
    q2=clue[idx,1+group]
    second=sender(source,q2)
    tile2,pos2=infer_locus(tray,q2)
    s2=score_reply(source[idx,second],tray,tile2,pos2,blank)
    return {'accuracy':((s1+s2).argmax(-1)==target).float().mean().item(),
            'first_group':(group==target//2).float().mean().item(),
            'first_tile':first,'second_tile':second,
            'first_locus':(tile,pos),'second_locus':(tile2,pos2)}

def summary(result):
    return {k:v for k,v in result.items() if k in ('accuracy','first_group')}
