"""Replay complete official Iconary games in a byte prefix."""
import json
import re
import sys
from statistics import mean

source = sys.stdin.buffer.read().decode('utf-8', errors='ignore')
position = re.search(r'"games"\s*:\s*\[\s*', source).end()
decoder = json.JSONDecoder()
records = []
while position < len(source):
    try:
        game, position = decoder.raw_decode(source, position)
    except ValueError:
        break
    states = game['game_states']
    results = []
    for cap in [1, 2, len(states)]:
        prefix = states[:cap]
        solved = any(g == game['game_phrase'] for state in prefix for g in state['guesses'])
        results.extend([solved, sum(len(state['guesses']) for state in prefix)])
    records.append(results)
    while position < len(source) and source[position] in ' ,\r\n\t':
        position += 1
print(len(records), [round(mean(c),4) for c in zip(*records)])
