"""Check state transitions and that the reply-only scorer matches batch scoring."""
import torch
from env import AdaptiveRGBGame
from evaluate_two_round import receiver_scores
from analyze_64_focus import focused_scores

g=AdaptiveRGBGame(n=16,seed=879,noise=.1)
full=receiver_scores(g.source,g.candidates)
first=g.locations[:,0]
reply=g.sender_reply(first)
assert g.stage=='second_request'
assert torch.allclose(reply['candidate_scores'],full[torch.arange(g.n),first],atol=1e-6)
branch=g.suggested_branch()
g.receiver_ask(branch)
second=g.locations[torch.arange(g.n),1+branch]
result=g.sender_reply(second)
assert g.stage=='done'
assert torch.allclose(result['candidate_scores'],full[torch.arange(g.n),first]+full[torch.arange(g.n),second],atol=1e-6)
assert result['reward'].shape==(g.n,)
print('environment smoke passed; reward_mean=',result['reward'].mean().item())

hard=AdaptiveRGBGame(n=16,seed=880,noise=.2,variant='64',receiver='focus')
first=hard.locations[:,0]
expected_first=focused_scores(hard.source,hard.candidates,hard.queries[:,0])[torch.arange(hard.n),first]
observed_first=hard.sender_reply(first)['candidate_scores']
assert torch.allclose(observed_first,expected_first,atol=1e-6)
branch=hard.suggested_branch()
hard.receiver_ask(branch)
second=hard.locations[torch.arange(hard.n),1+branch]
expected_second=focused_scores(hard.source,hard.candidates,hard.active_query)[torch.arange(hard.n),second]
observed_final=hard.sender_reply(second)['candidate_scores']
assert torch.allclose(observed_final,expected_first+expected_second,atol=1e-6)
print('64-mark focused environment smoke passed')

symmetric=AdaptiveRGBGame(n=32,seed=881,noise=.2,variant='symmetric64',receiver='focus')
first=symmetric.locations[:,0]
expected_first=focused_scores(symmetric.source,symmetric.candidates,symmetric.queries[:,0])[torch.arange(symmetric.n),first]
assert torch.allclose(symmetric.sender_reply(first)['candidate_scores'],expected_first,atol=1e-6)
branch=symmetric.suggested_branch()
symmetric.receiver_ask(branch)
second=symmetric.locations[torch.arange(symmetric.n),1+branch]
expected_second=focused_scores(symmetric.source,symmetric.candidates,symmetric.active_query)[torch.arange(symmetric.n),second]
result=symmetric.sender_reply(second)
assert torch.allclose(result['candidate_scores'],expected_first+expected_second,atol=1e-6)
print('symmetric 64-mark environment smoke passed; reward_mean=',result['reward'].mean().item())

from train_symmetric_256 import focused_scores as focused_scores_256
dense=AdaptiveRGBGame(n=8,seed=882,noise=.2,variant='symmetric256',receiver='focus')
first=dense.locations[:,0]
expected_first=focused_scores_256(dense.source,dense.candidates,dense.queries[:,0])[torch.arange(dense.n),first]
assert torch.allclose(dense.sender_reply(first)['candidate_scores'],expected_first,atol=1e-6)
branch=dense.suggested_branch()
dense.receiver_ask(branch)
second=dense.locations[torch.arange(dense.n),1+branch]
expected_second=focused_scores_256(dense.source,dense.candidates,dense.active_query)[torch.arange(dense.n),second]
result=dense.sender_reply(second)
assert torch.allclose(result['candidate_scores'],expected_first+expected_second,atol=1e-6)
print('symmetric 256-mark environment smoke passed; reward_mean=',result['reward'].mean().item())

from visual_query_eval import focused_scores as glyph_scores
visual=AdaptiveRGBGame(n=16,seed=883,noise=.05,variant='visual64',receiver='glyph')
assert visual.observe('sender')['visual_clue_rgb'].shape==(16,3,8,8)
first=visual.locations[:,0]
expected_first=glyph_scores(visual.source,visual.candidates,visual.queries[:,0])[torch.arange(visual.n),first]
assert torch.allclose(visual.sender_reply(first)['candidate_scores'],expected_first,atol=1e-6)
branch=visual.suggested_branch()
visual.receiver_ask(branch)
second=visual.locations[torch.arange(visual.n),1+branch]
expected_second=glyph_scores(visual.source,visual.candidates,visual.active_query)[torch.arange(visual.n),second]
result=visual.sender_reply(second)
assert torch.allclose(result['candidate_scores'],expected_first+expected_second,atol=1e-6)
print('visual-clue RGB environment smoke passed; reward_mean=',result['reward'].mean().item())
