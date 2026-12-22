"""Two-turn RGB communication with a visual glyph in B's request."""
import torch
from torch.nn import functional as F
from experiment_query import PALETTE

def _bits(v):
    shifts=torch.arange(4,device=v.device)
    return ((v[...,None]>>shifts)&1).float()

def episodes(n,seed,device='cpu',noise=.1,with_candidates=True,template_ids=None):
    g=torch.Generator(device=device).manual_seed(seed);idx=torch.arange(n,device=device)
    query=torch.rand(n,64,device=device,generator=g).argsort(1)[:,:3]
    pos=torch.rand(n,4,device=device,generator=g).argsort(1)
    code=torch.empty(n,4,3,dtype=torch.long,device=device)
    code[:,0,0]=pos[:,0];code[:,1,0]=pos[:,0]
    code[:,2,0]=pos[:,1];code[:,3,0]=pos[:,1]
    code[:,0,1]=pos[:,1];code[:,1,1]=pos[:,2]
    code[:,2,1]=pos[:,3];code[:,3,1]=pos[:,3]
    code[:,0,2]=pos[:,3];code[:,1,2]=pos[:,3]
    code[:,2,2]=pos[:,0];code[:,3,2]=pos[:,2]
    # Exclude the two trivial all-equal glyphs; each request is a 2x2 pattern.
    allowed=torch.tensor(template_ids if template_ids is not None else list(range(1,15)),device=device,dtype=torch.long)
    template=_bits(allowed[torch.randint(len(allowed),(n,3),device=device,generator=g)])
    shared=torch.randint(2,(n,4,64,4),device=device,generator=g).float()
    for j in range(3):
        flip=torch.randint(4,(n,4),device=device,generator=g)
        decoy=template[:,j,None,:].expand(-1,4,-1).clone()
        decoy.scatter_(2,flip[:,:,None],1-decoy.gather(2,flip[:,:,None]))
        shared[idx,:,query[:,j],:]=decoy
    scenes=[]
    for k in range(4):
        glyphs=shared.clone()
        for j in range(3):glyphs[idx,code[:,k,j],query[:,j],:]=template[:,j,:]
        scenes.append(glyphs)
    latent=torch.stack(scenes,1)
    target=torch.randint(4,(n,),device=device,generator=g)
    source_bits=latent[idx,target];locations=code[idx,target]
    base=PALETTE.to(device)[torch.rand(n,4,device=device,generator=g).argsort(1)]
    def render(glyphs,jitter):
        grid=glyphs.view(n,4,8,8,2,2).permute(0,1,2,4,3,5).reshape(n,4,1,16,16)
        exposure=1+torch.randn(n,4,1,1,1,device=device,generator=g)*jitter
        rgb=base[...,None,None]*exposure+.18*(2*grid-1)
        return (rgb+noise*torch.randn(rgb.shape,device=device,generator=g)).clamp(0,1)
    source=render(source_bits,0)
    candidates=torch.stack([render(latent[:,k],.2) for k in range(4)],1) if with_candidates else None
    glyph=template.view(n,3,1,2,2).expand(-1,-1,3,-1,-1)
    clue=F.interpolate(glyph.reshape(n*3,3,2,2),size=(8,8),mode='nearest').view(n,3,3,8,8)
    clue=(.2+.6*clue+.04*torch.randn(clue.shape,device=device,generator=g)).clamp(0,1)
    return source,candidates,query,clue,locations,target,code

def invariant_check(n=2048,seed=7,device='cpu'):
    source,tray,query,clue,loc,target,code=episodes(n,seed,device)
    idx=torch.arange(n,device=device)
    assert torch.equal(loc,code[idx,target])
    assert clue.shape==(n,3,3,8,8)
    counts=torch.bincount(target,minlength=4).float()/n
    assert (counts-.25).abs().max()<.04
    return counts.tolist()

if __name__=='__main__':print(invariant_check())
