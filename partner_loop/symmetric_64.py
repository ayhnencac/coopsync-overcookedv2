"""Leakage-free four-candidate, two-turn RGB communication generator.

The four candidate latent scenes are built before choosing a uniform target.
Consequently candidate-only observations are independent of the target label.
"""
import torch
from torch.nn import functional as F
from experiment_query import PALETTE


def episodes(n,seed,device='cpu',noise=.1):
    g=torch.Generator(device=device).manual_seed(seed);idx=torch.arange(n,device=device)
    query=torch.rand(n,64,device=device,generator=g).argsort(1)[:,:3]
    pos=torch.rand(n,4,device=device,generator=g).argsort(1)
    # Candidate code: q0 separates groups; q1/q2 resolve the selected group.
    # Every candidate has one active mark for every query, so no candidate
    # has privileged brightness or marker count.
    code=torch.empty(n,4,3,dtype=torch.long,device=device)
    code[:,0,0]=pos[:,0];code[:,1,0]=pos[:,0]
    code[:,2,0]=pos[:,1];code[:,3,0]=pos[:,1]
    code[:,0,1]=pos[:,1];code[:,1,1]=pos[:,2]
    code[:,2,1]=pos[:,3];code[:,3,1]=pos[:,3]
    code[:,0,2]=pos[:,3];code[:,1,2]=pos[:,3]
    code[:,2,2]=pos[:,0];code[:,3,2]=pos[:,2]
    shared=torch.randint(2,(n,4,64),device=device,generator=g).float()
    for j in range(3):shared[idx,:,query[:,j]]=0
    candidates=[]
    for k in range(4):
        scene=shared.clone()
        for j in range(3):scene[idx,code[:,k,j],query[:,j]]=1
        candidates.append(scene)
    latent=torch.stack(candidates,1)
    target=torch.randint(4,(n,),device=device,generator=g)
    source_bits=latent[idx,target]
    locations=code[idx,target]
    base=PALETTE.to(device)[torch.rand(n,4,device=device,generator=g).argsort(1)]
    def render(bits,jitter):
        grid=F.interpolate(bits.reshape(n*4,1,8,8),size=(16,16),mode='nearest').view(n,4,1,16,16)
        exposure=1+torch.randn(n,4,1,1,1,device=device,generator=g)*jitter
        x=base[...,None,None]*exposure+.18*(2*grid-1)
        return (x+noise*torch.randn(x.shape,device=device,generator=g)).clamp(0,1)
    source=render(source_bits,0)
    tray=torch.stack([render(latent[:,k],.2) for k in range(4)],1)
    return source,tray,query,locations,target,code


def invariant_check(n=4096,seed=13,device='cpu'):
    x,tray,q,loc,target,code=episodes(n,seed,device)
    idx=torch.arange(n,device=device)
    assert torch.equal(loc,code[idx,target])
    assert torch.all(code[:,0,0]==code[:,1,0])
    assert torch.all(code[:,2,0]==code[:,3,0])
    assert torch.all(code[:,0,0]!=code[:,2,0])
    assert torch.all(code[:,0,1]!=code[:,1,1])
    assert torch.all(code[:,2,2]!=code[:,3,2])
    counts=torch.bincount(target,minlength=4).float()/n
    assert (counts-.25).abs().max()<.04
    return counts.tolist()

if __name__=='__main__':
    print(invariant_check(n=4096))
