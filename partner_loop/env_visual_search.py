"""Stateful two-agent RGB-only visual-request referential game."""
import torch
from visual_search_16 import episodes
from visual_search_eval import infer_position,score_reply

class VisualSearchGame:
    def __init__(self,n=1,seed=0,device='cpu',noise=.05):
        self.source,self.candidates,self.clues,self._positions,self._locations,self._target,self._code=episodes(n,seed,device,noise)
        self.n=n;self.device=device;self.stage='first_reply'
        self.active_node=torch.zeros(n,dtype=torch.long,device=device)
        self.scores=torch.zeros(n,4,device=device);self.sent=[]

    def observe(self,agent):
        if agent=='sender':
            if self.stage not in ('first_reply','second_reply'):raise RuntimeError('No sender request pending')
            idx=torch.arange(self.n,device=self.device)
            return {'rgb_tiles':self.source.clone(),'visual_clue_rgb':self.clues[idx,self.active_node].clone()}
        if agent=='receiver':
            return {'candidate_rgb':self.candidates.clone(),'visual_clue_options_rgb':self.clues.clone(),
                    'candidate_scores':self.scores.clone(),'stage':self.stage}
        raise ValueError('agent must be sender or receiver')

    def sender_reply(self,tile_index):
        if self.stage not in ('first_reply','second_reply'):raise RuntimeError('No sender reply expected')
        tile=torch.as_tensor(tile_index,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((tile<0)|(tile>=4)):raise ValueError('tile index out of range')
        idx=torch.arange(self.n,device=self.device)
        clue=self.clues[idx,self.active_node]
        position=infer_position(self.candidates,clue)
        crop=self.source[idx,tile]
        self.scores+=score_reply(crop,self.candidates[idx,:,tile],position)
        self.sent.append((tile.clone(),crop.clone()))
        if self.stage=='first_reply':self.stage='second_request'
        else:self.stage='done'
        result={'rgb_reply':crop.clone(),'tile_index':tile.clone(),'candidate_scores':self.scores.clone()}
        if self.stage=='done':
            prediction=self.scores.argmax(-1)
            result.update(prediction=prediction,reward=(prediction==self._target).float())
        return result

    def suggested_branch(self):
        if self.stage!='second_request':raise RuntimeError('First reply required')
        return (torch.logsumexp(self.scores[:,2:],-1)>torch.logsumexp(self.scores[:,:2],-1)).long()

    def receiver_ask(self,branch):
        if self.stage!='second_request':raise RuntimeError('Second request unavailable')
        branch=torch.as_tensor(branch,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((branch<0)|(branch>=2)):raise ValueError('branch must be 0 or 1')
        self.active_node=1+branch;self.stage='second_reply'
        idx=torch.arange(self.n,device=self.device)
        return {'visual_clue_rgb':self.clues[idx,self.active_node].clone()}

    def reward(self):
        if self.stage!='done':raise RuntimeError('Episode not complete')
        return (self.scores.argmax(-1)==self._target).float()
