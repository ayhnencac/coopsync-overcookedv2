"""Stateful RGB+text pointer-chain game with private agent observations."""
import torch

from visual_pointer_chain import episodes
from visual_pointer_chain_eval import (infer_locus,infer_destination,
                                       follow_second_pointer,score_reply)


class PointerChainGame:
    def __init__(self,n=1,seed=0,device='cpu',noise=.05):
        (self.source,self.candidates,self.clues,self.directions,self.depths,
         self._glyph_pos,self._glyph_tile,self._first,self._destination,
         self._target,self._code)=episodes(n,seed,device,noise)
        self.n=n;self.device=device;self.stage='first_reply'
        self.active_node=torch.zeros(n,dtype=torch.long,device=device)
        self.scores=torch.zeros(n,4,device=device)

    def observe(self,agent):
        if agent=='sender':
            if self.stage not in ('first_reply','second_reply'):
                raise RuntimeError('No sender request pending')
            idx=torch.arange(self.n,device=self.device)
            direction=self.directions[idx,self.active_node]
            depth=self.depths[idx,self.active_node]
            return {'rgb_tiles':self.source.clone(),
                    'visual_clue_rgb':self.clues[idx,self.active_node].clone(),
                    'direction_text':['LEFT' if d==0 else 'RIGHT' for d in direction.tolist()],
                    'hop_count_text':['ONE HOP' if h==1 else 'TWO HOPS' for h in depth.tolist()]}
        if agent=='receiver':
            return {'candidate_rgb':self.candidates.clone(),
                    'visual_clue_options_rgb':self.clues.clone(),
                    'direction_options_text':[['LEFT' if d==0 else 'RIGHT' for d in row]
                                              for row in self.directions.tolist()],
                    'hop_count_options_text':[['ONE HOP' if h==1 else 'TWO HOPS' for h in row]
                                              for row in self.depths.tolist()],
                    'candidate_scores':self.scores.clone(),'stage':self.stage}
        raise ValueError('agent must be sender or receiver')

    def sender_reply(self,tile_index):
        if self.stage not in ('first_reply','second_reply'):
            raise RuntimeError('No sender reply expected')
        tile=torch.as_tensor(tile_index,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((tile<0)|(tile>=4)):raise ValueError('tile index out of range')
        idx=torch.arange(self.n,device=self.device)
        q=self.clues[idx,self.active_node]
        d=self.directions[idx,self.active_node]
        h=self.depths[idx,self.active_node]
        crop=self.source[idx,tile]
        clue_tile,clue_pos=infer_locus(self.candidates,q)
        first=infer_destination(self.candidates,clue_tile,clue_pos,d)
        second=follow_second_pointer(self.candidates,first)
        destination=torch.where(h==1,first,second)
        self.scores+=score_reply(crop,self.candidates,destination,self.active_node)
        self.stage='second_request' if self.stage=='first_reply' else 'done'
        result={'rgb_reply':crop.clone(),'candidate_scores':self.scores.clone()}
        if self.stage=='done':
            prediction=self.scores.argmax(-1)
            result.update(prediction=prediction,reward=(prediction==self._target).float())
        return result

    def suggested_branch(self):
        if self.stage!='second_request':raise RuntimeError('First reply required')
        return (torch.logsumexp(self.scores[:,2:],-1)>
                torch.logsumexp(self.scores[:,:2],-1)).long()

    def receiver_ask(self,branch):
        if self.stage!='second_request':raise RuntimeError('Second request unavailable')
        branch=torch.as_tensor(branch,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((branch<0)|(branch>1)):raise ValueError('branch must be 0 or 1')
        self.active_node=1+branch;self.stage='second_reply'
        return self.observe('sender')

    def reward(self):
        if self.stage!='done':raise RuntimeError('Episode not complete')
        return (self.scores.argmax(-1)==self._target).float()
