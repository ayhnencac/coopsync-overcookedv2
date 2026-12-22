"""Evaluate exact-distribution senders on held-out tile colors."""
import argparse
import torch
import symmetric_64
from sweep_symmetric import run

if __name__=='__main__':
    # Same luminance range and contrast mechanism, different tile hues.
    symmetric_64.PALETTE=torch.tensor([[.25,.65,.65],[.65,.25,.65],[.65,.50,.25],[.55,.55,.55]])
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--checkpoints',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--n',type=int,default=2048)
    p.add_argument('--noises',type=float,nargs='+',default=[.1,.2])
    p.add_argument('--train-seeds',type=int,nargs='+',default=[41,42,43])
    p.add_argument('--test-seeds',type=int,nargs='+',default=[1012731,1012732,1012733])
    run(p.parse_args())
