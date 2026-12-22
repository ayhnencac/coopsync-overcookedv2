"""Predict the first recorded follower move for each instruction, on held-out games."""
import json
import re
import sys
from pathlib import Path
from collections import Counter
import numpy as np


def games(path):
    source = Path(path).read_text(errors='ignore')
    decoder = json.JSONDecoder()
    pos = 1
    while pos < len(source):
        match = re.match(r'[\s,]*"[^"]+"\s*:\s*', source[pos:pos+120])
        if not match:
            break
        try:
            item, pos = decoder.raw_decode(source, pos + match.end())
        except ValueError:
            break
        yield item


def samples(path):
    data = []
    ids = set()
    groups = []
    for game in games(path):
        ids.add(game['game_id'])
        instructions = {}
        for event in game['actions']:
            index = event.get('instruction_id')
            if event['type'] == 'instruction':
                instructions[index] = event['instruction']
            elif (event['type'] == 'movement' and event['character'] == 'Follower'
                  and event['action'] != 'initial' and index in instructions):
                groups.append(game["game_id"])
                data.append((instructions.pop(index), event['action']))
    return ids, data, groups


train_ids, train, _ = samples(sys.argv[1])
test_ids, test, groups = samples(sys.argv[2])
assert train_ids.isdisjoint(test_ids)
counts = Counter(word for msg, _ in train for word in re.findall(r'\w+',msg.lower()))
vocab = {w:i for i,w in enumerate(w for w,n in counts.items() if n>=4)}
classes = sorted(set(label for _,label in train))
def features(data):
    x = np.zeros((len(data),len(vocab)+1))
    x[:,-1] = 1
    for i,(msg,_) in enumerate(data):
        for w in re.findall(r'\w+',msg.lower()):
            if w in vocab:
                x[i,vocab[w]] = 1
    return x
x = features(train)
labels = np.array([label for _,label in test])
y = np.array([[label==c for c in classes] for _,label in train],float)
weight = np.linalg.solve(x.T@x+10*np.eye(x.shape[1]),x.T@y)
def accuracy(data):
    return np.mean(np.asarray(classes)[(features(data)@weight).argmax(1)]==labels)
print(len(train_ids),len(train),len(test_ids),len(test),accuracy(test),np.mean(labels==classes[y.sum(0).argmax()]), np.mean([len(m.encode()) for m,_ in test]))

# The sender reveals a four-word prefix. A one-byte request reveals the suffix.
def split_message(message):
    words = list(re.finditer(r'\S+', message))
    end = words[3].end() if len(words) > 4 else len(message)
    return message[:end], message[end:]


def prefix_predictions(data):
    parts = [split_message(message) for message, _ in data]
    scores = features([(prefix, '') for prefix, _ in parts]) @ weight
    top = np.sort(scores, axis=1)[:, -2:]
    margins = top[:, 1] - top[:, 0]
    return scores.argmax(1), margins, parts


_, train_margins, train_parts = prefix_predictions(train)
threshold = np.median([margin for margin, (_, suffix) in zip(train_margins, train_parts) if suffix])
first, margins, parts = prefix_predictions(test)
full = (features(test) @ weight).argmax(1)
base_cost = np.array([len(prefix.encode()) for prefix, _ in parts])
extra_cost = np.array([1 + len(suffix.encode()) if suffix else 0 for _, suffix in parts])
ask = (margins <= threshold) & (extra_cost > 0)
random_probability = (ask @ extra_cost) / extra_cost.sum()
first_correct = np.asarray(classes)[first] == labels
full_correct = np.asarray(classes)[full] == labels
random_correct = np.where(extra_cost > 0, (1-random_probability)*first_correct + random_probability*full_correct, first_correct)
print(json.dumps(dict(prefix_accuracy=first_correct.mean(), prefix_bytes=base_cost.mean(),
    adaptive_accuracy=np.where(ask, full_correct, first_correct).mean(),
    adaptive_bytes=(base_cost + ask*extra_cost).mean(), request_fraction=ask.mean(),
    matched_random_accuracy=random_correct.mean(), matched_random_bytes=(base_cost+random_probability*extra_cost).mean())))

# Conditional on the fitted policies, resample whole held-out games.
gain = np.where(ask, full_correct, first_correct) - random_correct
_, group_index = np.unique(groups, return_inverse=True)
sizes = np.bincount(group_index)
gains = np.bincount(group_index, weights=gain)
draws = np.random.default_rng(42).integers(len(sizes), size=(5000, len(sizes)))
interval = np.quantile(gains[draws].sum(1) / sizes[draws].sum(1), [0.025, 0.975])
print("adaptive minus matched random, game bootstrap interval", interval.tolist())
