"""Stateful asymmetric RGB communication environment for adaptive two-turn play."""
import torch
from torch.nn import functional as F
from train_adaptive import episodes
from train_adaptive_64 import episodes as episodes64
from symmetric_64 import episodes as symmetric_episodes
from symmetric_256 import episodes as symmetric_256_episodes
from visual_query_64 import episodes as visual_query_episodes


def score_reply(crop,candidate_tiles):
    """Score only the transmitted crop against its four candidate counterparts."""
    a=crop.mean(1,keepdim=True);b=candidate_tiles.mean(2,keepdim=True)
    a=a-a.mean((-1,-2),keepdim=True);b=b-b.mean((-1,-2),keepdim=True)
    return -(a[:,None]-b).square().mean((-1,-2,-3))


def score_reply_focus(crop,candidate_tiles,query):
    """Compare only B's requested 2x2 RGB mark."""
    n=len(crop);side=crop.shape[-1];marks=(side//2)**2
    source=F.avg_pool2d(crop.mean(1,keepdim=True),2).view(n,marks)
    candidates=F.avg_pool2d(candidate_tiles.mean(2).reshape(n*4,1,side,side),2).view(n,4,marks)
    source=source-source.mean(-1,keepdim=True)
    candidates=candidates-candidates.mean(-1,keepdim=True)
    s=source.gather(-1,query[:,None]).squeeze(-1)
    t=candidates.gather(-1,query[:,None,None].expand(-1,4,1)).squeeze(-1)
    return -(s[:,None]-t).square()

def score_reply_glyph(crop,candidate_tiles,query):
    """Match only the requested 2x2 glyph of the transmitted RGB crop."""
    n=len(crop);idx=torch.arange(n,device=crop.device)
    s=crop.reshape(n,3,8,2,8,2).permute(0,2,4,1,3,5).reshape(n,64,3,4)
    t=candidate_tiles.reshape(n,4,3,8,2,8,2).permute(0,1,3,5,2,4,6).reshape(n,4,64,3,4)
    sv=s[idx,query]-crop.mean((-1,-2))[...,None]
    tv=t[idx,:,query]-candidate_tiles.mean((-1,-2))[...,None]
    return -(sv[:,None]-tv).square().mean((-1,-2))


class AdaptiveRGBGame:
    """B asks a mark query; A replies with one indexed RGB tile at each turn."""
    def __init__(self,n=1,seed=0,device='cpu',noise=.1,variant='16',receiver='whole'):
        if variant not in ('16','64','symmetric64','symmetric256','visual64'):raise ValueError('unknown variant')
        if receiver not in ('whole','focus','glyph'):raise ValueError('receiver must be whole, focus, or glyph')
        if receiver=='focus' and variant not in ('64','symmetric64','symmetric256'):raise ValueError('focus receiver requires at least 64-mark tiles')
        if receiver=='glyph' and variant!='visual64':raise ValueError('glyph receiver requires visual64')
        if variant=='symmetric64':
            self.source,self.candidates,self.queries,self.locations,self.target,self.candidate_code=symmetric_episodes(n,seed,device,noise)
        elif variant=='symmetric256':
            self.source,self.candidates,self.queries,self.locations,self.target,self.candidate_code=symmetric_256_episodes(n,seed,device,noise)
        elif variant=='visual64':
            self.source,self.candidates,self.queries,self.clues,self.locations,self.target,self.candidate_code=visual_query_episodes(n,seed,device,noise)
        else:
            generator=episodes64 if variant=='64' else episodes
            self.source,self.candidates,self.queries,self.locations,self.target=generator(n,seed,device,noise)
        self.n=n;self.device=device;self.stage='first_reply'
        self.variant=variant;self.receiver=receiver
        self.active_query=self.queries[:,0]
        if variant=='visual64':self.active_clue=self.clues[:,0]
        self.scores=torch.zeros(n,4,device=device)
        self.sent=[]

    def observe(self,agent):
        if agent=='sender':
            if self.stage not in ('first_reply','second_reply'):raise RuntimeError('No request awaits a sender reply')
            result={'rgb_tiles':self.source.clone(),'request':self.active_query.clone()}
            if self.variant=='visual64':result['visual_clue_rgb']=self.active_clue.clone()
            return result
        if agent=='receiver':
            result={'candidate_rgb':self.candidates.clone(),'candidate_scores':self.scores.clone(),
                    'initial_request':self.queries[:,0].clone(),
                    'second_request_options':self.queries[:,1:].clone(),
                    'stage':self.stage}
            if self.variant=='visual64':result['visual_clue_options_rgb']=self.clues.clone()
            return result
        raise ValueError('agent must be sender or receiver')

    def sender_reply(self,tile_index):
        if self.stage not in ('first_reply','second_reply'):raise RuntimeError('No sender reply expected')
        tile_index=torch.as_tensor(tile_index,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((tile_index<0)|(tile_index>=4)):raise ValueError('tile index out of range')
        idx=torch.arange(self.n,device=self.device)
        crop=self.source[idx,tile_index]
        candidate_tiles=self.candidates[idx,:,tile_index]
        if self.receiver=='focus':
            self.scores+=score_reply_focus(crop,candidate_tiles,self.active_query)
        elif self.receiver=='glyph':
            self.scores+=score_reply_glyph(crop,candidate_tiles,self.active_query)
        else:
            self.scores+=score_reply(crop,candidate_tiles)
        self.sent.append((tile_index.clone(),crop.clone()))
        if self.stage=='first_reply':
            self.stage='second_request'
            return {'rgb_reply':crop.clone(),'tile_index':tile_index.clone(),'candidate_scores':self.scores.clone()}
        self.stage='done'
        prediction=self.scores.argmax(-1)
        return {'rgb_reply':crop.clone(),'tile_index':tile_index.clone(),
                'prediction':prediction,'reward':(prediction==self.target).float(),
                'candidate_scores':self.scores.clone()}

    def receiver_ask(self,branch):
        if self.stage!='second_request':raise RuntimeError('Second request is unavailable')
        branch=torch.as_tensor(branch,device=self.device,dtype=torch.long).reshape(self.n)
        if torch.any((branch<0)|(branch>=2)):raise ValueError('branch must be 0 or 1')
        self.active_query=self.queries[torch.arange(self.n,device=self.device),1+branch]
        if self.variant=='visual64':self.active_clue=self.clues[torch.arange(self.n,device=self.device),1+branch]
        self.stage='second_reply'
        return {'request':self.active_query.clone()}

    def suggested_branch(self):
        if self.stage!='second_request':raise RuntimeError('First reply required')
        left=torch.logsumexp(self.scores[:,:2],-1)
        right=torch.logsumexp(self.scores[:,2:],-1)
        return (right>left).long()
