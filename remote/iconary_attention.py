"""Shared-weight recurrent attention for offline redraw allocation."""
import json
import re
import sys
from pathlib import Path

import torch
from torch import nn


def dataset(path):
    text = Path(path).read_bytes().decode(errors='ignore')
    pos = re.search(r'"games"\s*:\s*\[\s*', text).end()
    decoder = json.JSONDecoder()
    examples = []
    while pos < len(text):
        try:
            game, pos = decoder.raw_decode(text, pos)
        except ValueError:
            break
        while pos < len(text) and text[pos] in ', \n\r\t':
            pos += 1
        states = game['game_states']
        first = states[0]
        if len(states)<2 or game['game_phrase'] in first['guesses']:
            continue
        status = first['status'][-1] if first['status'] else []
        feedback = [len(status)/10,status.count(2)/10,status.count(1)/10,len(first['guesses'])/10]
        icons = [[i[k] for k in ('x','y','width','height')] for i in first['drawing']]
        examples.append((feedback,icons or [[0.0]*4],game['game_phrase'] in states[1]['guesses']))
    f, icons, y = zip(*examples)
    padded = nn.utils.rnn.pad_sequence([torch.tensor(x).float() for x in icons],batch_first=True)
    mask = torch.arange(padded.size(1))[None,:] < torch.tensor(list(map(len,icons)))[:,None]
    return torch.tensor(f), padded, mask, torch.tensor(y).float()


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.feedback = nn.Linear(4,16)
        self.icon = nn.Linear(4,16)
        self.update = nn.GRUCell(16,16)
        self.score = nn.Linear(16,1)

    def forward(self,f,x,mask,depth):
        h = self.feedback(f).tanh()
        tokens = self.icon(x).tanh()
        for _ in range(depth):
            logits = (tokens*h[:,None]).sum(-1)/4
            attn = logits.masked_fill(~mask,float('-inf')).softmax(1)
            h = self.update((attn[:,:,None]*tokens).sum(1),h)
        return self.score(h).squeeze(1)


if __name__ == '__main__':
    train = dataset(sys.argv[1])
    test = dataset(sys.argv[2])
    torch.set_num_threads(1)
    for seed in range(5):
        for depth in (1,3):
            torch.manual_seed(seed)
            model = Gate()
            opt = torch.optim.AdamW(model.parameters(),lr=0.005)
            for epoch in range(100):
                opt.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(model(*train[:3],depth),train[3])
                loss.backward()
                opt.step()
            with torch.no_grad():
                order = model(*test[:3],depth).argsort(descending=True,stable=True)
                budget = len(order)//2
                print(seed,depth,len(train[3]),len(order),budget,int(test[3][order[:budget]].sum()),flush=True)
