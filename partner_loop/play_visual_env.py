"""Replay trained RGB-glyph sender through the stateful two-agent protocol."""
import argparse,json
from pathlib import Path
import torch
from env import AdaptiveRGBGame
from train_visual_matcher import VisualTemplateMatcher,evaluate

def run(a):
    game=AdaptiveRGBGame(n=a.n,seed=a.seed,device=a.device,noise=a.noise,
                         variant='visual64',receiver='glyph')
    m=VisualTemplateMatcher().to(a.device)
    m.load_state_dict(torch.load(a.checkpoint,map_location=a.device,weights_only=True));m.eval()
    with torch.no_grad():
        first_obs=game.observe('sender')
        first=m(first_obs['rgb_tiles'],first_obs['request'],first_obs['visual_clue_rgb']).argmax(-1)
        game.sender_reply(first)
        branch=game.suggested_branch()
        game.receiver_ask(branch)
        second_obs=game.observe('sender')
        second=m(second_obs['rgb_tiles'],second_obs['request'],second_obs['visual_clue_rgb']).argmax(-1)
        terminal=game.sender_reply(second)
        offline=evaluate(m,game.source,game.candidates,game.queries,game.clues,game.locations,game.target)
    online=terminal['reward'].mean().item()
    assert abs(online-offline['accuracy'])<1e-7
    result=dict(seed=a.seed,noise=a.noise,n=a.n,online_accuracy=online,offline_accuracy=offline['accuracy'],
                branch_accuracy=(branch==game.target//2).float().mean().item())
    Path(a.output).write_text(json.dumps(result,indent=2));print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--n',type=int,default=1024);p.add_argument('--seed',type=int,default=1512733)
    p.add_argument('--noise',type=float,default=.08);p.add_argument('--device',default='cuda');run(p.parse_args())
