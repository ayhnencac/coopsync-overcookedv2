"""End-to-end play through the stateful two-agent interface."""
import argparse,json
from pathlib import Path
import torch
from env import AdaptiveRGBGame
from experiment_query import Sender
from train_adaptive_64 import Sender64

def run(a):
    rows=[]
    for seed in a.test_seeds:
        for mode in ['self','head','loop']:
            game=AdaptiveRGBGame(n=a.n,seed=seed,device=a.device,noise=a.noise,
                                 variant=a.variant,receiver=a.receiver)
            model=(Sender64(a.width) if a.variant=='64' else Sender(a.width)).to(a.device)
            model.load_state_dict(torch.load(Path(a.models)/f'{a.train_seed}-{mode}.pt',map_location=a.device,weights_only=True));model.eval()
            with torch.no_grad():
                obs=game.observe('sender')
                first=model(obs['rgb_tiles'],obs['request'],mode).argmax(-1)
                game.sender_reply(first)
                branch=game.suggested_branch()
                game.receiver_ask(branch)
                obs=game.observe('sender')
                second=model(obs['rgb_tiles'],obs['request'],mode).argmax(-1)
                terminal=game.sender_reply(second)
                rows.append(dict(test_seed=seed,mode=mode,accuracy=terminal['reward'].mean().item(),first_locator=(first==game.locations[:,0]).float().mean().item(),second_locator=(second==game.locations[torch.arange(game.n,device=a.device),1+branch]).float().mean().item(),group_accuracy=(branch==game.target//2).float().mean().item()))
                print(rows[-1],flush=True)
    Path(a.output).write_text(json.dumps(dict(config=vars(a),rows=rows),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--models',required=True);p.add_argument('--device',default='cuda');p.add_argument('--width',type=int,default=8);p.add_argument('--variant',choices=['16','64'],default='16');p.add_argument('--receiver',choices=['whole','focus'],default='whole');p.add_argument('--train-seed',type=int,default=11);p.add_argument('--n',type=int,default=2048);p.add_argument('--noise',type=float,default=.1);p.add_argument('--test-seeds',type=int,nargs='+',default=[81231,81232,81233]);run(p.parse_args())
