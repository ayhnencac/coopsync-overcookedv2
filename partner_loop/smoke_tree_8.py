"""Verify three-turn state transitions and reply-only scoring."""
import torch
from env_tree_8 import TreeRGBGame
from eval_tree_8 import scores

g=TreeRGBGame(n=32,seed=1234,noise=.2)
idx=torch.arange(g.n)
expected=torch.zeros(g.n,8)
for turn in range(3):
    assert g.stage==('first_reply','second_reply','third_reply')[turn]
    obs=g.observe('sender');query=obs['request'];node=g.active_node.clone()
    tile=g.locations[idx,node]
    expected+=scores(g.source,g.candidates,query)[idx,tile]
    result=g.sender_reply(tile)
    assert torch.allclose(result['candidate_scores'],expected,atol=1e-6)
    if turn<2:
        assert g.stage==('second_request','third_request')[turn]
        g.receiver_ask(g.suggested_branch())
assert g.stage=='done'
assert torch.equal(result['prediction'],expected.argmax(-1))
assert result['reward'].shape==(g.n,)
print('tree8 environment smoke passed; reward_mean=',result['reward'].mean().item())
