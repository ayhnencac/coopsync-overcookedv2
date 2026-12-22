"""Paired RGB mosaic matching. Each receiver asks about a different ambiguous tile."""
import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

COLORS = [[0.8, 0.2, 0.2], [0.2, 0.8, 0.2], [0.2, 0.2, 0.8], [0.8, 0.8, 0.2]]
WORDS = ["red", "green", "blue", "yellow"]


def episodes(n, seed, device, noise):
    rng = torch.Generator(device=device).manual_seed(seed)
    palette = torch.tensor(COLORS, device=device)
    order = torch.rand(n, 4, generator=rng, device=device).argsort(1)
    bases = palette[order][..., None, None]
    # Balanced positive/negative texture pairs give identical RGB means in the preview.
    def textures():
        bits = torch.rand(n, 4, 1, 8, 4, device=device, generator=rng)
        bits = (bits > 0.5).float() * 0.24 - 0.12
        return torch.stack([bits, -bits], -1).flatten(-2)
    image = bases + textures()
    other = bases + textures()
    paired = image.repeat_interleave(2, 0)
    loc = order[:, :2].reshape(-1)
    idx = torch.arange(2*n, device=device)
    foil = paired.clone()
    foil[idx, loc] = other.repeat_interleave(2, 0)[idx, loc]
    target = torch.randint(2, (2*n,), generator=rng, device=device)
    tray = torch.stack([paired, foil], 1)
    tray = torch.where(target[:, None,None,None,None,None].bool(), tray.flip(1), tray)
    tray += noise*torch.randn(tray.shape, device=device, generator=rng)
    return paired, tray, target


def receiver_request(preview, tray):
    # Match preview colors to candidate tiles and request the most disputed tile.
    disagreement = (tray[:, 0]-tray[:, 1]).square().mean((2,3,4))
    chosen = disagreement.argmax(1)
    color = preview[torch.arange(len(chosen),device=chosen.device),chosen]
    palette = color.new_tensor(COLORS)
    return (color[:,None]-palette).square().sum(-1).argmin(1)


def receiver_scores(crops, tray):
    # Compare candidate-specific appearance, marginalizing over possible tile locations.
    distance = (crops[:, :, None, None]-tray[:,None]).square().mean((-1,-2,-3))
    return -distance.min(-1).values


class Sender(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(3*8*8,32)
        self.shared = nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
        self.words = nn.Embedding(5,32)
        self.modulate = nn.Linear(32,64)
        self.readout = nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))

    def forward(self, pixels, request, mode):
        h = self.embed(pixels.flatten(2))
        h = h + self.shared(h)
        if mode == "self":
            request = torch.full_like(request,4)
        cue = self.words(request)[:,None].expand_as(h)
        if mode == "loop":
            scale, shift = self.modulate(cue).chunk(2,-1)
            h = h + self.shared(h*(1+scale)+shift)
        else:
            h = h + self.shared(h)
            # Same trainable conditioning projection, applied only at readout.
            scale, shift = self.modulate(cue).chunk(2,-1)
            cue = cue*(1+scale)+shift
        return self.readout(torch.cat([h,cue],-1)).squeeze(-1)


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in args.seeds:
        for mode in ['self','head','loop']:
            torch.manual_seed(seed)
            model=Sender().to(args.device)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            for step in range(args.steps):
                img,tray,target=episodes(48,100000*seed+step,args.device,.015)
                req=receiver_request(img.mean((-1,-2)),tray)
                utility=receiver_scores(img,tray).mul(1500).softmax(-1)
                reward=utility.gather(-1,target[:,None,None].expand(-1,4,1)).squeeze(-1)
                logits=model(img,req,mode)
                loss=-(logits.softmax(-1)*reward.detach()).sum(-1).mean()
                opt.zero_grad();loss.backward();opt.step()
            torch.save(model.state_dict(),out/f'{seed}-{mode}.pt')
            with torch.no_grad():
                for noise in [.015,.08]:
                    img,tray,target=episodes(512,args.test_seed,args.device,noise)
                    req=receiver_request(img.mean((-1,-2)),tray)
                    score=receiver_scores(img,tray)
                    for swapped in [False,True]:
                        cue=req.view(-1,2).flip(1).flatten() if swapped else req
                        selected=model(img,cue,mode).argmax(1)
                        choices=score[torch.arange(len(img),device=args.device),selected].argmax(-1)
                        correct=(choices==target).view(-1,2).float().mean(1)
                        rows.append(dict(seed=seed,mode=mode,noise=noise,swapped=swapped,accuracy=correct.mean().item(),pair_scores=correct.tolist()))
            (out/'results.json').write_text(json.dumps(dict(config=vars(args),rows=rows)))
            print(seed,mode,rows[-2]['accuracy'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]);p.add_argument('--steps',type=int,default=200)
    p.add_argument('--test-seed',type=int,default=929110)
    run(p.parse_args())
