"""Two-hop RGB+text request with equally valid pointers on both sides."""
import torch
from torch.nn import functional as F
from experiment_query import PALETTE

def bits(v):return ((v[...,None]>>torch.arange(16,device=v.device))&1).float()

def episodes(n,seed,device='cpu',noise=.05,with_candidates=True):
    g=torch.Generator(device=device).manual_seed(seed);idx=torch.arange(n,device=device)
    glyph_pos=torch.stack([torch.randint(1,3,(n,),device=device,generator=g)+4*j for j in range(3)],1)
    direction=torch.randint(2,(n,3),device=device,generator=g)
    glyph_tile=torch.randint(4,(n,3),device=device,generator=g)
    destination=torch.randint(4,(n,3),device=device,generator=g)
    other_destination=(destination+torch.randint(1,4,(n,3),device=device,generator=g))%4
    template=bits(torch.randint(1,65535,(n,3),device=device,generator=g))
    shared=torch.randint(2,(n,4,16,16),device=device,generator=g).float()
    for j in range(3):
        shared[idx,glyph_tile[:,j],glyph_pos[:,j]]=template[:,j]
        left=torch.where(direction[:,j]==0,destination[:,j],other_destination[:,j])
        right=torch.where(direction[:,j]==1,destination[:,j],other_destination[:,j])
        for offset,pointer_target in ((-1,left),(1,right)):
            pointer=torch.cat((pointer_target[:,None].bitwise_and(1).float().expand(-1,8),
                               pointer_target[:,None].bitwise_right_shift(1).float().expand(-1,8)),1)
            shared[idx,glyph_tile[:,j],glyph_pos[:,j]+offset]=pointer
    # Randomize attribute polarity per episode. For each request, the target
    # attribute is marginally balanced, so A cannot infer the requested side
    # from a biased attribute value without reading LEFT/RIGHT.
    code=torch.empty(n,4,3,dtype=torch.long,device=device)
    root=torch.randint(2,(n,),device=device,generator=g)
    code[:,0:2,0]=root[:,None];code[:,2:4,0]=(1-root)[:,None]
    left=torch.randint(2,(n,),device=device,generator=g)
    left_inactive=torch.randint(2,(n,),device=device,generator=g)
    code[:,0,1]=left;code[:,1,1]=1-left;code[:,2:4,1]=left_inactive[:,None]
    right=torch.randint(2,(n,),device=device,generator=g)
    right_inactive=torch.randint(2,(n,),device=device,generator=g)
    code[:,2,2]=right;code[:,3,2]=1-right;code[:,0:2,2]=right_inactive[:,None]
    latent=shared[:,None].expand(-1,4,-1,-1,-1).clone()
    for k in range(4):
        for j in range(3):
            attr=shared[idx,destination[:,j],12+j].clone()
            attr[:,0]=code[idx,k,j].float()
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
