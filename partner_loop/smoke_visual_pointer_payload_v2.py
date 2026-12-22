"""Check text+RGB request interface and image-only reply scorer."""
import torch
from env_visual_pointer_payload_v2 import PointerGame
from visual_pointer_payload_eval import evaluate

def main():
    game=PointerGame(n=128,seed=1521,noise=.08)
    idx=torch.arange(game.n)
    def oracle(x,q,d):
        node=(game.clues-q[:,None]).square().flatten(2).sum(-1).argmin(-1)
        return game._destination[idx,node]
    offline=evaluate(oracle,game.source,game.candidates,game.clues,game.directions,game._target)
    obs=game.observe('sender')
    assert set(obs)=={'rgb_tiles','visual_clue_rgb','direction_text'}
    assert set(obs['direction_text'])<=set(('LEFT','RIGHT'))
    first=game.sender_reply(oracle(game.source,obs['visual_clue_rgb'],game.directions[:,0]))
    assert 'tile_index' not in first and 'rgb_reply' in first
    branch=game.suggested_branch();game.receiver_ask(branch)
    obs=game.observe('sender')
    second=oracle(game.source,obs['visual_clue_rgb'],game.directions[idx,game.active_node])
    result=game.sender_reply(second)
    assert abs(result['reward'].mean().item()-offline['accuracy'])<1e-7
    print({'offline':offline,'online':result['reward'].mean().item(),'reply_exposes_index':False})

if __name__=='__main__':main()
