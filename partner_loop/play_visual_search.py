"""Replay trained coordinate-free RGB sender through two-agent stateful API."""
import argparse,json
from pathlib import Path
import torch
from env_visual_search import VisualSearchGame
from train_visual_search import VisualSearchSender,evaluate

def run(a):
    game=VisualSearchGame(n=a.n,seed=a.seed,device=a.device,noise=a.noise)
    model=VisualSearchSender().to(a.device)
    model.load_state_dict(torch.load(a.checkpoint,map_location=a.device,weights_only=True));model.eval()
    with torch.no_grad():
        first_obs=game.observe('sender')
        first=model(first_obs['rgb_tiles'],first_obs['visual_clue_rgb'],'early').argmax(-1)
        game.sender_reply(first)
        branch=game.suggested_branch();game.receiver_ask(branch)
        second_obs=game.observe('sender')
        second=model(second_obs['rgb_tiles'],second_obs['visual_clue_rgb'],'early').argmax(-1)
        result=game.sender_reply(second)
        offline=evaluate(model,'early',game.source,game.candidates,game.clues,
                         game._positions,game._locations,game._target)
    online=result['reward'].mean().item()
    assert abs(online-offline['accuracy'])<1e-7
    summary=dict(seed=a.seed,noise=a.noise,n=a.n,online_accuracy=online,
                 offline_accuracy=offline['accuracy'],branch_accuracy=(branch==game._target//2).float().mean().item())
    Path(a.output).write_text(json.dumps(summary,indent=2));print(summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,default=2112733);p.add_argument('--noise',type=float,default=.08)
    p.add_argument('--n',type=int,default=1024);p.add_argument('--device',default='cuda');run(p.parse_args())
