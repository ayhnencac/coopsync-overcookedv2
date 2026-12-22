"""Check image-only reply boundary and online/offline scoring agreement."""
import torch
from env_visual_search_payload import PayloadGame
from visual_search_payload_eval import evaluate,score_reply,infer_locus,summary

def main():
    game=PayloadGame(n=64,seed=731,device='cpu',noise=.08)
    idx=torch.arange(game.n)
    source=game.observe('sender')
    receiver=game.observe('receiver')
    assert set(source)=={'rgb_tiles','visual_clue_rgb'}
    assert not any('tile_index' in k or 'position' in k for k in receiver)
    def oracle(x,q):
        which=(game.clues-q[:,None]).square().flatten(2).sum(-1).argmin(-1)
        return game._query_tile[idx,which]
    offline=summary(evaluate(oracle,game.source,game.candidates,game.clues,game._target))
    first=oracle(game.source,game.clues[:,0])
    crop=game.source[idx,first]
    tile,pos=infer_locus(game.candidates,game.clues[:,0])
    expected=score_reply(crop,game.candidates,tile,pos)
    reply=game.sender_reply(first)
    assert 'tile_index' not in reply and torch.equal(reply['rgb_reply'],crop)
    assert torch.equal(reply['candidate_scores'],expected)
    branch=game.suggested_branch()
    game.receiver_ask(branch)
    q2=game.observe('sender')['visual_clue_rgb']
    second=oracle(game.source,q2)
    reply=game.sender_reply(second)
    assert abs(reply['reward'].mean().item()-offline['accuracy'])<1e-7
    print({'offline':offline,'online':reply['reward'].mean().item(),'reply_exposes_index':False})

if __name__=='__main__':main()
