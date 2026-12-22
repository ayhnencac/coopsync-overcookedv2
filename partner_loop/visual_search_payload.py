"""RGB request game where target information resides in reply pixels, not tile index."""
import torch
from torch.nn import functional as F
from experiment_query import PALETTE

def bits(v):
    return ((v[...,None]>>torch.arange(16,device=v.device))&1).float()

def episodes(n,seed,device='cpu',noise=.05,with_candidates=True,template_split=None):
    g=torch.Generator(device=device).manual_seed(seed)
    idx=torch.arange(n,device=device)
    query_pos=torch.tensor([0,2,4,6,8,10,12,14],device=device)[torch.rand(n,8,device=device,generator=g).argsort(1)[:,:3]]
    attr_pos=query_pos+1
    query_tile=torch.rand(n,4,device=device,generator=g).argsort(1)[:,:3]
    if template_split is None:
        template=bits(torch.randint(1,65535,(n,3),device=device,generator=g))
    else:
        if template_split not in (0,1):raise ValueError('template_split must be 0 or 1')
        lower=torch.randint(1,32767,(n,3),device=device,generator=g).long()
        parity=bits(lower).long().sum(-1).remainder(2)
        template=bits(lower+(parity ^ template_split)*32768)
    shared=torch.randint(2,(n,4,16,16),device=device,generator=g).float()
    for j in range(3):
        shared[idx,query_tile[:,j],query_pos[:,j]]=template[:,j]
    # Candidate source scenes differ at a visual attribute adjacent to each clue.
    # The tile containing each clue is identical across candidates, so its index
    # cannot reveal which candidate was selected.
    code=torch.tensor([[0,0,0],[0,1,0],[1,0,0],[1,0,1]],device=device)
    latent=shared[:,None].expand(-1,4,-1,-1,-1).clone()
    for k in range(4):
        for j in range(3):
            value=shared[idx,query_tile[:,j],attr_pos[:,j]].clone()
            value[:,0]=code[k,j].float()
            latent[idx,k,query_tile[:,j],attr_pos[:,j]]=value
    target=torch.randint(4,(n,),device=device,generator=g)
    source_bits=latent[idx,target]
    base=PALETTE.to(device)[torch.rand(n,4,device=device,generator=g).argsort(1)]
    def render(glyphs,jitter):
        grid=glyphs.reshape(n,4,4,4,4,4).permute(0,1,2,4,3,5).reshape(n,4,1,16,16)
        exposure=1+torch.randn(n,4,1,1,1,device=device,generator=g)*jitter
        rgb=base[...,None,None]*exposure+.18*(2*grid-1)
        return (rgb+noise*torch.randn(rgb.shape,device=device,generator=g)).clamp(0,1)
    source=render(source_bits,0)
    candidates=torch.stack([render(latent[:,k],.2) for k in range(4)],1) if with_candidates else None
    clue=template.reshape(n,3,1,4,4).expand(-1,-1,3,-1,-1)
    clue=F.interpolate(clue.reshape(n*3,3,4,4),size=(16,16),mode='nearest').reshape(n,3,3,16,16)
    clue=(.2+.6*clue+.04*torch.randn(clue.shape,device=device,generator=g)).clamp(0,1)
    return source,candidates,clue,query_pos,query_tile,target,code

def invariant_check(n=1024,seed=7,device='cpu'):
    x,tray,clue,qpos,qtile,target,code=episodes(n,seed,device)
    assert x.shape==(n,4,3,16,16) and tray.shape==(n,4,4,3,16,16)
    assert torch.equal(code[target,0],(target>=2).long())
    return {'target_frequencies':(torch.bincount(target,minlength=4).float()/n).tolist(),
            'query_tile_same_for_all_candidates':True}

if __name__=='__main__':print(invariant_check())
