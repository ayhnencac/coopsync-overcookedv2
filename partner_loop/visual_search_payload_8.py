"""Three-turn, eight-candidate payload-essential RGB relay."""
import torch
from torch.nn import functional as F
from experiment_query import PALETTE

def bits(v):return ((v[...,None]>>torch.arange(16,device=v.device))&1).float()

def episodes(n,seed,device='cpu',noise=.05,with_candidates=True):
    g=torch.Generator(device=device).manual_seed(seed);idx=torch.arange(n,device=device)
    pos=torch.tensor([0,2,4,6,8,10,12,14],device=device)[torch.rand(n,8,device=device,generator=g).argsort(1)[:,:7]]
    tile=torch.randint(4,(n,7),device=device,generator=g)
    template=bits(torch.randint(1,65535,(n,7),device=device,generator=g))
    shared=torch.randint(2,(n,4,16,16),device=device,generator=g).float()
    for j in range(7):shared[idx,tile[:,j],pos[:,j]]=template[:,j]
    # Binary decision tree: 0=root, 1/2=second turn, 3..6=third turn.
    code=torch.zeros(8,7,dtype=torch.long,device=device)
    for k in range(8):
        group=k//4;pair=(k%4)//2
        code[k,0]=group
        code[k,1+group]=pair
        code[k,3+2*group+pair]=k%2
    latent=shared[:,None].expand(-1,8,-1,-1,-1).clone()
    for k in range(8):
        for j in range(7):
            value=shared[idx,tile[:,j],pos[:,j]+1].clone()
            value[:,0]=code[k,j].float()
            latent[idx,k,tile[:,j],pos[:,j]+1]=value
    target=torch.randint(8,(n,),device=device,generator=g)
    source_bits=latent[idx,target]
    base=PALETTE.to(device)[torch.rand(n,4,device=device,generator=g).argsort(1)]
    def render(glyphs,jitter):
        grid=glyphs.reshape(n,4,4,4,4,4).permute(0,1,2,4,3,5).reshape(n,4,1,16,16)
        exposure=1+torch.randn(n,4,1,1,1,device=device,generator=g)*jitter
        rgb=base[...,None,None]*exposure+.18*(2*grid-1)
        return (rgb+noise*torch.randn(rgb.shape,device=device,generator=g)).clamp(0,1)
    source=render(source_bits,0)
    candidates=torch.stack([render(latent[:,k],.2) for k in range(8)],1) if with_candidates else None
    clue=template.reshape(n,7,1,4,4).expand(-1,-1,3,-1,-1)
    clue=F.interpolate(clue.reshape(n*7,3,4,4),size=(16,16),mode='nearest').reshape(n,7,3,16,16)
    clue=(.2+.6*clue+.04*torch.randn(clue.shape,device=device,generator=g)).clamp(0,1)
    return source,candidates,clue,pos,tile,target,code

if __name__=='__main__':
    x,tray,clue,pos,tile,target,code=episodes(128,19)
    assert x.shape==(128,4,3,16,16) and tray.shape==(128,8,4,3,16,16)
    print(torch.bincount(target,minlength=8).tolist())
