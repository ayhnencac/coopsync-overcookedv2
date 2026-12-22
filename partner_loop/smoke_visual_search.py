"""Check RGB-only message boundary and stateful score updates."""
import torch
from env_visual_search import VisualSearchGame
from visual_search_eval import infer_position,score_reply

game=VisualSearchGame(n=16,seed=888,noise=.05)
idx=torch.arange(game.n);expected=torch.zeros(game.n,4)
for turn in range(2):
    sender=game.observe('sender')
    assert set(sender)=={'rgb_tiles','visual_clue_rgb'}
    clue=sender['visual_clue_rgb'];position=infer_position(game.candidates,clue)
    tile=game._locations[idx,game.active_node]
    expected+=score_reply(game.source[idx,tile],game.candidates[idx,:,tile],position)
    result=game.sender_reply(tile)
    assert torch.allclose(result['candidate_scores'],expected,atol=1e-7)
    if turn==0:
        assert game.stage=='second_request'
        game.receiver_ask(game.suggested_branch())
assert game.stage=='done'
assert torch.equal(result['prediction'],expected.argmax(-1))
print('RGB-only visual-search game smoke passed; reward_mean=',game.reward().mean().item())
