"""Deep supervision and stability stopping on partner-conditioned icon tokens."""
import sys
import torch
from torch.nn import functional as F
from iconary_attention import Gate, dataset

train, test = map(dataset,sys.argv[1:3])
torch.set_num_threads(1)
for seed in range(5):
    torch.manual_seed(seed)
    model = Gate()
    opt = torch.optim.AdamW(model.parameters(),lr=.005)
    for _ in range(100):
        opt.zero_grad()
        loss = sum(F.binary_cross_entropy_with_logits(model(*train[:3],d),train[3]) for d in (1,2,3))/3
        loss.backward()
        opt.step()
    with torch.no_grad():
        f,x,mask,y = test
        def read(hidden,tokens,visible):
            attention = ((tokens*hidden[:,None]).sum(-1)/4).masked_fill(~visible,float('-inf')).softmax(1)
            return model.update((tokens*attention[:,:,None]).sum(1),hidden)
        tokens = model.icon(x).tanh()
        h1 = read(model.feedback(f).tanh(),tokens,mask)
        previous = model.score(h1).flatten().sigmoid()
        h2 = read(h1,tokens,mask)
        current = model.score(h2).flatten().sigmoid()
        active = (current-previous).abs() > .02
        adaptive = current.clone()
        if active.any():
            adaptive[active] = model.score(read(h2[active],tokens[active],mask[active])).flatten().sigmoid()
        full = model.score(read(h2,tokens,mask)).flatten().sigmoid()
        def selected(scores):
            selection = torch.zeros_like(y, dtype=torch.bool)
            selection[scores.argsort(descending=True, stable=True)[:len(y)//2]] = True
            return selection

        first = selected(previous)
        second = selected(current)
        added = second & ~first
        removed = first & ~second
        assert added.sum() == removed.sum()
        print(seed, "second_read", "reassigned", int(added.sum()),
              "new_recoveries", int(y[added].sum()),
              "displaced_recoveries", int(y[removed].sum()), flush=True)
        for name, scores, depth in [('fixed1',previous,1),('fixed3',full,3),('adaptive',adaptive,2+active.float().mean().item())]:
            order = scores.argsort(descending=True,stable=True)[:len(y)//2]
            print(seed,name,int(y[order].sum()),round(depth,4),flush=True)
