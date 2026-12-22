"""Held-out tile hues for the RGB visual-clue communication game."""
import argparse
import torch
import visual_query_64
from ablate_visual_matcher import run

if __name__=='__main__':
    visual_query_64.PALETTE=torch.tensor([[.25,.65,.65],[.65,.25,.65],[.65,.50,.25],[.55,.55,.55]])
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--checkpoints',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--n',type=int,default=2048)
    p.add_argument('--train-seeds',type=int,nargs='+',default=[101,102,103])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[1712731,1712732,1712733])
    p.add_argument('--noises',type=float,nargs='+',default=[.05,.08]);run(p.parse_args())
