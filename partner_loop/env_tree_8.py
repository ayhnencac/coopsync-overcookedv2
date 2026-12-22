"""Stateful three-turn, eight-candidate RGB communication game."""
import torch
from torch.nn import functional as F
from tree_8 import episodes

def score_reply_focus(crop,candidate_tiles,query):
    n,k=candidate_tiles.shape[:2]
    s=F.avg_pool2d(crop.mean(1,keepdim=True),2).view(n,64)
    t=F.avg_pool2d(candidate_tiles.mean(2).reshape(n*k,1,16,16),2).view(n,k,64)
    s=s-s.mean(-1,keepdim=True);t=t-t.mean(-1,keepdim=True)
    sv=s.gather(-1,query[:,None]).squeeze(-1)
    tv=t.gather(-1,query[:,None,None].expand(-1,k,1)).squeeze(-1)
    return -(sv[:,None]-tv).square()

class TreeRGBGame:
    def __init__(self,n=1,seed=0,device='cpu',noise=.1):
        self.source,self.candidates,self.queries,self.locations,self.target,self.code=episodes(n,seed,device,noise)
        self.n=n;self.device=device;self.scores=torch.zeros(n,8,device=device)
        self.stage='first_reply';self.active_node=torch.zeros(n,dtype=torch.long,device=device)
        self.sent=[]

    def observe(self,agent):
        if agent=='sender':
            if self.stage not in ('first_reply','second_reply','third_reply'):raise RuntimeError('No sender request pending')
            return {'rgb_tiles':self.source.clone(),'request':self.queries[torch.arange(self.n,device=self.device),self.active_node].clone()}
        if agent=='receiver':
            return {'candidate_rgb':self.candidates.clone(),'query_tree':self.queries.clone(),
                    'candidate_scores':self.scores.clone(),'stage':self.stage}
        raise ValueError('agent must be sender or receiver')

    def sender_reply(self,tile_index):
        if self.stage not in ('first_reply','second_reply','third_reply'):raise RuntimeError('No sender reply expected')
        tile=torch.as_tensor(tile_index,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((tile<0)|(tile>=4)):raise ValueError('tile index out of range')
        idx=torch.arange(self.n,device=self.device)
        query=self.queries[idx,self.active_node]
        crop=self.source[idx,tile]
        self.scores+=score_reply_focus(crop,self.candidates[idx,:,tile],query)
        self.sent.append((tile.clone(),crop.clone()))
        if self.stage=='first_reply':self.stage='second_request'
        elif self.stage=='second_reply':self.stage='third_request'
        else:self.stage='done'
        result={'rgb_reply':crop.clone(),'tile_index':tile.clone(),'candidate_scores':self.scores.clone()}
        if self.stage=='done':
            prediction=self.scores.argmax(-1)
            result.update(prediction=prediction,reward=(prediction==self.target).float())
        return result

    def receiver_ask(self,branch):
        if self.stage not in ('second_request','third_request'):raise RuntimeError('No branch request pending')
        branch=torch.as_tensor(branch,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((branch<0)|(branch>=2)):raise ValueError('branch must be 0 or 1')
        if self.stage=='second_request':
            self.active_node=1+branch;self.stage='second_reply'
        else:
            self.active_node=3+2*(self.active_node-1)+branch;self.stage='third_reply'
        return {'request':self.queries[torch.arange(self.n,device=self.device),self.active_node].clone()}

    def suggested_branch(self):
        if self.stage=='second_request':
            left=torch.logsumexp(self.scores[:,:4],-1)
            right=torch.logsumexp(self.scores[:,4:],-1)
            return (right>left).long()
        if self.stage=='third_request':
            idx=torch.arange(self.n,device=self.device)
            group=self.active_node-1
            start=group*4
            left=torch.logsumexp(self.scores[idx[:,None],start[:,None]+torch.arange(2,device=self.device)],-1)
            right=torch.logsumexp(self.scores[idx[:,None],start[:,None]+2+torch.arange(2,device=self.device)],-1)
            return (right>left).long()
        raise RuntimeError('No branch request pending')
