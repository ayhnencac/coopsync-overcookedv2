"""Three-turn payload-essential RGB relay with separate agent observations."""
import torch
from visual_search_payload_8 import episodes
from visual_search_payload_8_eval import infer_locus,score_reply

class PayloadGame8:
    def __init__(self,n=1,seed=0,device='cpu',noise=.05):
        self.source,self.candidates,self.clues,self._query_pos,self._query_tile,self._target,self._code=episodes(n,seed,device,noise)
        self.n=n;self.device=device;self.stage='first_reply'
        self.active_node=torch.zeros(n,dtype=torch.long,device=device)
        self.group=torch.zeros(n,dtype=torch.long,device=device)
        self.scores=torch.zeros(n,8,device=device)

    def observe(self,agent):
        if agent=='sender':
            if self.stage not in ('first_reply','second_reply','third_reply'):raise RuntimeError('No sender request pending')
            idx=torch.arange(self.n,device=self.device)
            return {'rgb_tiles':self.source.clone(),'visual_clue_rgb':self.clues[idx,self.active_node].clone()}
        if agent=='receiver':
            return {'candidate_rgb':self.candidates.clone(),'visual_clue_options_rgb':self.clues.clone(),
                    'candidate_scores':self.scores.clone(),'stage':self.stage}
        raise ValueError('agent must be sender or receiver')

    def sender_reply(self,tile_index):
        if self.stage not in ('first_reply','second_reply','third_reply'):raise RuntimeError('No sender reply expected')
        tile=torch.as_tensor(tile_index,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((tile<0)|(tile>=4)):raise ValueError('tile index out of range')
        idx=torch.arange(self.n,device=self.device)
        q=self.clues[idx,self.active_node]
        crop=self.source[idx,tile]
        estimated_tile,estimated_position=infer_locus(self.candidates,q)
        self.scores+=score_reply(crop,self.candidates,estimated_tile,estimated_position)
        self.stage={'first_reply':'second_request','second_reply':'third_request','third_reply':'done'}[self.stage]
        result={'rgb_reply':crop.clone(),'candidate_scores':self.scores.clone()}
        if self.stage=='done':
            prediction=self.scores.argmax(-1)
            result.update(prediction=prediction,reward=(prediction==self._target).float())
        return result

    def suggested_branch(self):
        if self.stage!='second_request':raise RuntimeError('First reply required')
        return (torch.logsumexp(self.scores[:,4:],-1)>torch.logsumexp(self.scores[:,:4],-1)).long()

    def receiver_ask_second(self,branch):
        if self.stage!='second_request':raise RuntimeError('Second request unavailable')
        branch=torch.as_tensor(branch,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((branch<0)|(branch>1)):raise ValueError('branch must be 0 or 1')
        self.group=branch;self.active_node=1+branch;self.stage='second_reply'
        return self.observe('sender')['visual_clue_rgb']

    def suggested_subbranch(self):
        if self.stage!='third_request':raise RuntimeError('Second reply required')
        idx=torch.arange(self.n,device=self.device)
        choices=torch.stack([torch.logsumexp(self.scores[:,2:4],-1)>torch.logsumexp(self.scores[:,:2],-1),
                             torch.logsumexp(self.scores[:,6:8],-1)>torch.logsumexp(self.scores[:,4:6],-1)],1)
        return choices[idx,self.group].long()

    def receiver_ask_third(self,subbranch):
        if self.stage!='third_request':raise RuntimeError('Third request unavailable')
        subbranch=torch.as_tensor(subbranch,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((subbranch<0)|(subbranch>1)):raise ValueError('subbranch must be 0 or 1')
        self.active_node=3+2*self.group+subbranch;self.stage='third_reply'
        return self.observe('sender')['visual_clue_rgb']

    def reward(self):
        if self.stage!='done':raise RuntimeError('Episode not complete')
        return (self.scores.argmax(-1)==self._target).float()
