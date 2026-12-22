"""Online/offline equivalence and RGB-only reply boundary for three turns."""
import torch
from env_visual_search_payload_8 import PayloadGame8
from visual_search_payload_8_eval import evaluate

def main():
    game=PayloadGame8(n=128,seed=821,noise=.08)
    idx=torch.arange(game.n)
    def oracle(x,q):
        node=(game.clues-q[:,None]).square().flatten(2).sum(-1).argmin(-1)
        return game._query_tile[idx,node]
    offline=evaluate(oracle,game.source,game.candidates,game.clues,game._target)
    assert set(game.observe('sender'))=={'rgb_tiles','visual_clue_rgb'}
    first=game.sender_reply(oracle(game.source,game.clues[:,0]))
    assert 'tile_index' not in first and 'rgb_reply' in first
    branch=game.suggested_branch();game.receiver_ask_second(branch)
    q2=game.observe('sender')['visual_clue_rgb']
    game.sender_reply(oracle(game.source,q2))
    subbranch=game.suggested_subbranch();game.receiver_ask_third(subbranch)
    q3=game.observe('sender')['visual_clue_rgb']
    final=game.sender_reply(oracle(game.source,q3))
    assert abs(final['reward'].mean().item()-offline['accuracy'])<1e-7
    print({'offline':offline,'online':final['reward'].mean().item(),'reply_exposes_index':False})

if __name__=='__main__':main()
