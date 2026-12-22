"""Public receiver prompt construction; no evaluator answers are read."""
import json
from harness import messages
from pilot import render
from selector.data import to_prose,render_facts

RULES=('You receive a request and a message from another agent. Coordinates are [x,y], x increases right and y increases down. '
       'Each neighbors record is a COMPLETE direct undirected neighbor list for its named node, including explicit empty lists. '
       'Unsent facts are unknown, not false. Answer each question using the message; if insufficient, make your best guess. '
       'Return only a JSON object mapping question IDs to booleans. ')

def request_packet(task,facts,representation,out,key,original=False):
    descriptions={'left_of':'strictly to the left of','above':'strictly above','connected':'directly connected by an edge to'}
    text=RULES+'\nRequest:\n'+'\n'.join(f"{q['id']}: Is node {q['a']} {descriptions[q['relation']]} node {q['b']}?" for q in task['request'])
    picture=None
    if original:
        picture=out/(key+'.png');render(task['scene'],picture);text+='\nMessage: original scene image.'
    elif representation=='json':text+='\nMessage: '+json.dumps(facts,separators=(',',':'))
    elif representation=='prose':text+='\nMessage: '+to_prose(facts)
    elif representation=='diagram':
        picture=out/(key+'.png');render_facts(facts,picture);text+='\nMessage: known-position grid and complete neighbor-list cards.'
    else:raise ValueError(representation)
    return messages(text,picture)

