"""Online/offline agreement and reply-boundary checks for the pointer chain."""
import torch

from env_visual_pointer_chain import PointerChainGame
from visual_pointer_chain_eval import evaluate


def main():
    torch.set_num_threads(4)
    for policy in ('oracle','random'):
        g=PointerChainGame(n=128,seed=4321)
        sender_obs=g.observe('sender');receiver_obs=g.observe('receiver')
        assert 'direction_text' in sender_obs and 'hop_count_text' in sender_obs
        assert 'candidate_rgb' not in sender_obs
        assert 'rgb_tiles' not in receiver_obs and '_target' not in receiver_obs
        idx=torch.arange(g.n)
        random_tiles=torch.randint(4,(g.n,3),generator=torch.Generator().manual_seed(991))
        choices=g._destination if policy=='oracle' else random_tiles
        def sender(x,q,d,h):
            node=(g.clues-q[:,None]).square().flatten(2).sum(-1).argmin(-1)
            return choices[idx,node]
        offline=evaluate(sender,g.source,g.candidates,g.clues,g.directions,g.depths,g._target)
        first=g.sender_reply(choices[:,0])
        assert 'rgb_reply' in first and 'tile_index' not in first
        branch=g.suggested_branch()
        g.receiver_ask(branch)
        second=g.sender_reply(choices[idx,g.active_node])
        assert torch.allclose(second['reward'].mean(),g.reward().mean())
        assert abs(g.reward().mean().item()-offline['accuracy'])<1e-6
        print(policy,{'online':g.reward().mean().item(),'offline':offline['accuracy']})


if __name__=='__main__':main()
