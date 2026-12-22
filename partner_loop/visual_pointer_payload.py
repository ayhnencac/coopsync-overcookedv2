"""Two-hop visual request: RGB glyph + LEFT/RIGHT token -> pointer -> RGB reply."""
import torch
from torch.nn import functional as F
from experiment_query import PALETTE

def bits(v):return ((v[...,None]>>torch.arange(16,device=v.device))&1).float()

def episodes(n,seed,device='cpu',noise=.05,with_candidates=True):
    g=torch.Generator(device=device).manual_seed(seed);idx=torch.arange(n,device=device)
    glyph_pos=torch.stack([torch.randint(1,3,(n,),device=device,generator=g)+4*j for j in range(3)],1)
    direction=torch.randint(2,(n,3),device=device,generator=g)
    pointer_pos=glyph_pos+torch.where(direction==0,-1,1)
    glyph_tile=torch.randint(4,(n,3),device=device,generator=g)
    destination=torch.randint(4,(n,3),device=device,generator=g)
    template=bits(torch.randint(1,65535,(n,3),device=device,generator=g))
    shared=torch.randint(2,(n,4,16,16),device=device,generator=g).float()
    for j in range(3):
        shared[idx,glyph_tile[:,j],glyph_pos[:,j]]=template[:,j]
        pointer=torch.cat((destination[:,j,None].bitwise_and(1).float().expand(-1,8),
                           destination[:,j,None].bitwise_right_shift(1).float().expand(-1,8)),1)
        shared[idx,glyph_tile[:,j],pointer_pos[:,j]]=pointer
    code=torch.tensor([[0,0,0],[0,1,0],[1,0,0],[1,0,1]],device=device)
    latent=shared[:,None].expand(-1,4,-1,-1,-1).clone()
    for k in range(4):
        for j in range(3):
            attr=shared[idx,destination[:,j],12+j].clone()
            attr[:,0]=code[k,j].float()
            latent[idx,k,destination[:,j],12+j]=attr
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
    return source,candidates,clue,direction,glyph_pos,glyph_tile,destination,target,code

if __name__=='__main__':
    x,tray,q,d,p,t,dest,y,code=episodes(128,11)
    assert x.shape==(128,4,3,16,16) and tray.shape==(128,4,4,3,16,16)
    print(torch.bincount(y,minlength=4).tolist())
