"""Unseen tile hues for coordinate-free RGB visual requests."""
import argparse
import torch
import visual_search_16
from ablate_visual_search import run

if __name__=='__main__':
    visual_search_16.PALETTE=torch.tensor([[.25,.65,.65],[.65,.25,.65],[.65,.50,.25],[.55,.55,.55]])
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--checkpoints',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--n',type=int,default=2048)
    p.add_argument('--train-seeds',type=int,nargs='+',default=[121,122,123])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[2312731,2312732,2312733])
    p.add_argument('--noises',type=float,nargs='+',default=[.05,.08]);run(p.parse_args())
