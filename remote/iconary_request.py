"""Offline second-drawing allocation among recorded games with an available redraw."""
import json
import re
import sys
from pathlib import Path
import numpy as np


def load(path, visual_passes=0):
    text = Path(path).read_bytes().decode(errors='ignore')
    pos = re.search(r'"games"\s*:\s*\[\s*', text).end()
    features, labels = [], []
    decoder = json.JSONDecoder()
    while pos < len(text):
        try:
            game, pos = decoder.raw_decode(text, pos)
        except ValueError:
            break
        while pos < len(text) and text[pos] in ', \n\r\t':
            pos += 1
        states = game['game_states']
        if len(states) < 2 or game['game_phrase'] in states[0]['guesses']:
            continue
        first = states[0]
        icons = first['drawing']
        status = first['status'][-1] if first['status'] else []
        features.append([len(icons), len(set(i['name'] for i in icons)),
                         len(first['guesses']), len(status), status.count(2),
                         status.count(1), sum(w == '_' for w in game['given_words'])])
        if visual_passes:
            # Query location starts at canvas center and follows nearby icon positions.
            geometry = np.array([[i['x'], i['y'], i['width'], i['height']] for i in icons],
                                dtype=float).reshape(-1, 4)
            query = np.full(2, 0.5)
            summary = np.zeros(4)
            if len(geometry):
                for _ in range(visual_passes):
                    logits = -8 * ((geometry[:, :2] - query) ** 2).sum(axis=1)
                    attention = np.exp(logits - logits.max())
                    summary = (attention / attention.sum()) @ geometry
                    query = summary[:2]
            features[-1].extend(summary.tolist())
        labels.append(game['game_phrase'] in states[1]['guesses'])
    return np.asarray(features), np.asarray(labels, dtype=float)


passes = int(sys.argv[3]) if len(sys.argv) > 3 else 0
x, y = load(sys.argv[1], passes)
test, outcomes = load(sys.argv[2], passes)
mean, scale = x.mean(0), x.std(0).clip(1e-8)
x = (x-mean)/scale
weight = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y-y.mean()))
scores = ((test-mean)/scale) @ weight
budget = len(test)//2
order = np.argsort(-scores, kind='stable')
learned = outcomes[order[:budget]].sum()/len(test)
random = outcomes.mean()*budget/len(test)
print(len(y),len(test),budget,learned,random)
