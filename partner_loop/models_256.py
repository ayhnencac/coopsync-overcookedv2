"""Matched query-placement senders for 256-mark RGB tiles."""
import math
import torch
from torch import nn
from train_adaptive_64 import Sender64
from train_attention_64 import AttentionSender

def add_xy(x):
    n=len(x);side=x.shape[-1]
    coord=torch.linspace(-1,1,side,device=x.device)
    yy,xx=torch.meshgrid(coord,coord,indexing='ij')
    spatial=torch.stack([yy,xx])[None,None].expand(n,4,-1,-1,-1)
    return torch.cat([x,spatial],2).flatten(0,1)

class PooledSender256(Sender64):
    def __init__(self,width=16):
        super().__init__(width)
        self.word=nn.Embedding(257,24)
    def forward(self,x,query,mode):
        n=len(x);z=self.conv1(add_xy(x))
        q=query if mode!='self' else torch.full_like(query,256)
        w=self.word(q)[:,None].expand(n,4,24).reshape(-1,24)
        scale,shift=self.film(w).chunk(2,-1)
        if mode=='loop':z=z*(1+scale[:,:,None,None])+shift[:,:,None,None]
        h=self.conv2(z)
        if mode=='head':w=w*(1+scale)+shift
        return self.head(torch.cat([h,w],-1)).view(n,4)

class AttentionSender256(AttentionSender):
    def __init__(self,channels=24):
        super().__init__(channels)
        self.word=nn.Embedding(256,channels)
        self.pos=nn.Parameter(torch.randn(1024,channels)*.01)
    def forward(self,x,q,mode):
        n=len(x);z=self.conv1(add_xy(x))
        w=self.word(q)[:,None].expand(n,4,-1).reshape(-1,self.word.embedding_dim)
        scale,shift=self.film(w).chunk(2,-1)
        if mode=='early':z=z*(1+scale[:,:,None,None])+shift[:,:,None,None]
        z=self.conv2(z).flatten(2).transpose(1,2)
        if mode=='late':w=w*(1+scale)+shift
        query=self.query(w)[:,None];key=self.key(z+self.pos[None])
        attention=(query*key).sum(-1)/math.sqrt(w.shape[-1])
        pooled=(attention.softmax(-1)[:,:,None]*z).sum(1)
        return self.head(torch.cat([pooled,w],-1)).view(n,4)

class SpatialMaskSender256(nn.Module):
    """Same parameters for late and image-level query placement."""
    def __init__(self,width=16):
        super().__init__()
        self.conv1=nn.Sequential(nn.Conv2d(6,24,3,padding=1),nn.GELU())
        self.conv2=nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.GELU(),
                                 nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(96,width),nn.GELU())
        self.word=nn.Sequential(nn.Linear(4,32),nn.GELU(),nn.Linear(32,24))
        self.head=nn.Sequential(nn.Linear(width+24,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,x,query,mode):
        n=len(x);device=x.device;side=x.shape[-1]
        row=torch.div(query,16,rounding_mode='floor').float();col=(query%16).float()
        xy=torch.stack((row/7.5-1,col/7.5-1,
                        torch.sin(row*math.pi/15),torch.sin(col*math.pi/15)),1)
        w=self.word(xy)
        coord=torch.linspace(-1,1,side,device=device)
        yy,xx=torch.meshgrid(coord,coord,indexing='ij')
        base=torch.stack([yy,xx])[None,None].expand(n,4,-1,-1,-1)
        mask=torch.zeros(n,1,side,side,device=device)
        if mode=='mask':
            r=(query//16)*2;c=(query%16)*2;idx=torch.arange(n,device=device)
            for dr in range(2):
                for dc in range(2):mask[idx,0,r+dr,c+dc]=1
        mask=mask[:,None].expand(n,4,-1,-1,-1)
        z=self.conv1(torch.cat([x,base,mask],2).flatten(0,1))
        h=self.conv2(z)
        w=w[:,None].expand(n,4,-1).reshape(n*4,-1)
        return self.head(torch.cat([h,w],-1)).view(n,4)

class CoordinateWord(nn.Module):
    def __init__(self,channels=24):
        super().__init__();self.embedding_dim=channels
        self.net=nn.Sequential(nn.Linear(4,48),nn.GELU(),nn.Linear(48,channels))
    def forward(self,query):
        row=torch.div(query,16,rounding_mode='floor').float();col=(query%16).float()
        xy=torch.stack((row/7.5-1,col/7.5-1,
                        torch.sin(row*math.pi/15),torch.sin(col*math.pi/15)),1)
        return self.net(xy)

class CoordinateAttentionSender256(AttentionSender256):
    """Spatial-token attention with a structured query coordinate embedding."""
    def __init__(self,channels=24):
        super().__init__(channels)
        self.word=CoordinateWord(channels)
