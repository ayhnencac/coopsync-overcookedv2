"""RGB+text request with variable one/two pointer traversals."""
import torch
from torch.nn import functional as F
from experiment_query import PALETTE

def bits(v):return ((v[...,None]>>torch.arange(16,device=v.device))&1).float()

def episodes(n,seed,device='cpu',noise=.05,with_candidates=True,palette_override=None,
             avoid_self_pointer=False,glyph_parity=None,glyph_popcount_parity=None):
    g=torch.Generator(device=device).manual_seed(seed);idx=torch.arange(n,device=device)
    glyph_pos=torch.stack([torch.randint(1,3,(n,),device=device,generator=g)+4*j for j in range(3)],1)
    direction=torch.randint(2,(n,3),device=device,generator=g)
    depth=torch.randint(2,(n,3),device=device,generator=g)+1
    glyph_tile=torch.randint(4,(n,3),device=device,generator=g)
    destination=torch.randint(4,(n,3),device=device,generator=g)
    other_destination=(destination+torch.randint(1,4,(n,3),device=device,generator=g))%4
    # Each tile contains a second pointer at patch 15; the text depth says
    # whether A should follow it. This mapping is shared by all candidates.
    if avoid_self_pointer:
        second_map=(torch.arange(4,device=device)[None]+
                    torch.randint(1,4,(n,4),device=device,generator=g))%4
    else:
        second_map=torch.randint(4,(n,4),device=device,generator=g)
    first_destination=destination.clone()
    destination=torch.where(depth==1,first_destination,
                            second_map.gather(1,first_destination))
    if glyph_parity is not None and glyph_popcount_parity is not None:
        raise ValueError('choose only one glyph identity split')
    if glyph_popcount_parity in (0,1):
        first=torch.randint(2,(n,3,15),device=device,generator=g)
        last=(first.sum(-1)%2)^glyph_popcount_parity
        all_bits=torch.cat((first,last[...,None]),-1)
        glyph_ids=(all_bits*(2**torch.arange(16,device=device))).sum(-1)
        # Avoid two trivial constant glyphs while preserving popcount parity.
        glyph_ids=torch.where(glyph_ids==0,torch.full_like(glyph_ids,3),glyph_ids)
        glyph_ids=torch.where(glyph_ids==65535,torch.full_like(glyph_ids,65532),glyph_ids)
    elif glyph_popcount_parity is not None:
        raise ValueError('glyph_popcount_parity must be 0, 1, or None')
    elif glyph_parity is None:
        glyph_ids=torch.randint(1,65535,(n,3),device=device,generator=g)
    elif glyph_parity in (0,1):
        glyph_ids=2*torch.randint(1,32767,(n,3),device=device,generator=g)+glyph_parity
    else:
        raise ValueError('glyph_parity must be 0, 1, or None')
    template=bits(glyph_ids)
    shared=torch.randint(2,(n,4,16,16),device=device,generator=g).float()
    for tile in range(4):
        pointer=second_map[:,tile]
        shared[:,tile,15]=torch.cat((pointer[:,None].bitwise_and(1).float().expand(-1,8),
                                     pointer[:,None].bitwise_right_shift(1).float().expand(-1,8)),1)
    for j in range(3):
        shared[idx,glyph_tile[:,j],glyph_pos[:,j]]=template[:,j]
        left=torch.where(direction[:,j]==0,first_destination[:,j],other_destination[:,j])
        right=torch.where(direction[:,j]==1,first_destination[:,j],other_destination[:,j])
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
    palette=PALETTE if palette_override is None else torch.as_tensor(palette_override)
    base=palette.to(device)[torch.rand(n,4,device=device,generator=g).argsort(1)]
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
    return source,candidates,clue,direction,depth,glyph_pos,glyph_tile,first_destination,destination,target,code

if __name__=='__main__':
    x,tray,q,d,h,p,t,first,dest,y,code=episodes(128,11)
    assert x.shape==(128,4,3,16,16) and tray.shape==(128,4,4,3,16,16)
    print(torch.bincount(y,minlength=4).tolist())
