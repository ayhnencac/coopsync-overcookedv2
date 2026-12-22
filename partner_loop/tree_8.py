"""Leakage-free eight-candidate, three-turn RGB communication tree."""
import torch
from torch.nn import functional as F
from experiment_query import PALETTE

def episodes(n,seed,device='cpu',noise=.1):
    g=torch.Generator(device=device).manual_seed(seed)
    idx=torch.arange(n,device=device)
    query=torch.rand(n,64,device=device,generator=g).argsort(1)[:,:7]
    # Seven internal nodes in a complete binary tree. Outside a node's
    # subtree, candidates share the same control tile at that mark.
    code=torch.full((n,8,7),2,dtype=torch.long,device=device)
    for k in range(8):
        top=k//4;middle=(k%4)//2;last=k%2
        code[:,k,0]=top
        code[:,k,1+top]=middle
        code[:,k,3+2*top+middle]=last
    shared=torch.randint(2,(n,4,64),device=device,generator=g).float()
    for j in range(7):shared[idx,:,query[:,j]]=0
    scenes=[]
    for k in range(8):
        bits=shared.clone()
        for j in range(7):bits[idx,code[:,k,j],query[:,j]]=1
        scenes.append(bits)
    latent=torch.stack(scenes,1)
    target=torch.randint(8,(n,),device=device,generator=g)
    source_bits=latent[idx,target]
    locations=code[idx,target]
    base=PALETTE.to(device)[torch.rand(n,4,device=device,generator=g).argsort(1)]
    def render(bits,jitter):
        grid=F.interpolate(bits.reshape(n*4,1,8,8),size=(16,16),mode='nearest').view(n,4,1,16,16)
        exposure=1+torch.randn(n,4,1,1,1,device=device,generator=g)*jitter
        rgb=base[...,None,None]*exposure+.18*(2*grid-1)
        return (rgb+noise*torch.randn(rgb.shape,device=device,generator=g)).clamp(0,1)
    source=render(source_bits,0)
    candidates=torch.stack([render(latent[:,k],.2) for k in range(8)],1)
    return source,candidates,query,locations,target,code

def invariant_check(n=4096,seed=23,device='cpu'):
    _,_,_,loc,target,code=episodes(n,seed,device)
    idx=torch.arange(n,device=device)
    assert torch.equal(loc,code[idx,target])
    assert torch.equal(code[:,0:4,0],torch.zeros_like(code[:,0:4,0]))
    assert torch.equal(code[:,4:8,0],torch.ones_like(code[:,4:8,0]))
    counts=torch.bincount(target,minlength=8).float()/n
    assert (counts-.125).abs().max()<.025
    return counts.tolist()

if __name__=='__main__':print(invariant_check())
