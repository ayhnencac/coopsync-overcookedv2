"""Two-turn RGB glyph communication without a coordinate in B's request."""
import torch
from torch.nn import functional as F
from experiment_query import PALETTE

def _bits(v):
    shifts=torch.arange(16,device=v.device)
    return ((v[...,None]>>shifts)&1).float()

def episodes(n,seed,device='cpu',noise=.05,with_candidates=True,template_split=None):
    g=torch.Generator(device=device).manual_seed(seed);idx=torch.arange(n,device=device)
    positions=torch.rand(n,16,device=device,generator=g).argsort(1)[:,:3]
    pos=torch.rand(n,4,device=device,generator=g).argsort(1)
    code=torch.empty(n,4,3,dtype=torch.long,device=device)
    code[:,0,0]=pos[:,0];code[:,1,0]=pos[:,0]
    code[:,2,0]=pos[:,1];code[:,3,0]=pos[:,1]
    code[:,0,1]=pos[:,1];code[:,1,1]=pos[:,2]
    code[:,2,1]=pos[:,3];code[:,3,1]=pos[:,3]
    code[:,0,2]=pos[:,3];code[:,1,2]=pos[:,3]
    code[:,2,2]=pos[:,0];code[:,3,2]=pos[:,2]
    if template_split is None:
        template=_bits(torch.randint(1,65535,(n,3),device=device,generator=g).long())
    else:
        if template_split not in (0,1): raise ValueError('template_split must be 0 or 1')
        lower=torch.randint(1,32767,(n,3),device=device,generator=g).long()
        parity=_bits(lower).long().sum(-1).remainder(2)
        upper=(parity ^ template_split)*32768
        template=_bits(lower+upper)
    shared=torch.randint(2,(n,4,16,16),device=device,generator=g).float()
    for j in range(3):
        flip=torch.randint(16,(n,4),device=device,generator=g)
        decoy=template[:,j,None,:].expand(-1,4,-1).clone()
        decoy.scatter_(2,flip[:,:,None],1-decoy.gather(2,flip[:,:,None]))
        shared[idx,:,positions[:,j],:]=decoy
    scenes=[]
    for k in range(4):
        glyphs=shared.clone()
        for j in range(3):glyphs[idx,code[:,k,j],positions[:,j],:]=template[:,j,:]
        scenes.append(glyphs)
    latent=torch.stack(scenes,1)
    target=torch.randint(4,(n,),device=device,generator=g)
    source_bits=latent[idx,target];locations=code[idx,target]
    base=PALETTE.to(device)[torch.rand(n,4,device=device,generator=g).argsort(1)]
    def render(glyphs,jitter):
        grid=glyphs.view(n,4,4,4,4,4).permute(0,1,2,4,3,5).reshape(n,4,1,16,16)
        exposure=1+torch.randn(n,4,1,1,1,device=device,generator=g)*jitter
        rgb=base[...,None,None]*exposure+.18*(2*grid-1)
        return (rgb+noise*torch.randn(rgb.shape,device=device,generator=g)).clamp(0,1)
    source=render(source_bits,0)
    candidates=torch.stack([render(latent[:,k],.2) for k in range(4)],1) if with_candidates else None
    clue=template.reshape(n,3,1,4,4).expand(-1,-1,3,-1,-1)
    clue=F.interpolate(clue.reshape(n*3,3,4,4),size=(16,16),mode='nearest').reshape(n,3,3,16,16)
    clue=(.2+.6*clue+.04*torch.randn(clue.shape,device=device,generator=g)).clamp(0,1)
    return source,candidates,clue,positions,locations,target,code

def invariant_check(n=1024,seed=7,device='cpu'):
    x,tray,clue,positions,loc,target,code=episodes(n,seed,device)
    assert torch.equal(loc,code[torch.arange(n,device=device),target])
    assert clue.shape==(n,3,3,16,16)
    return (torch.bincount(target,minlength=4).float()/n).tolist()

if __name__=='__main__':print(invariant_check())
