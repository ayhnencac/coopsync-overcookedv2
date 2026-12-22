"""Content-matched message encodings. Never read evaluator truth here."""
import json
import re

SCHEMA = ('Return only JSON: {"nodes":{"A":[0,0],...},"edges":[["A","B"],...]}. '
          'Coordinates are integer grid column x and row y in 0..3; x increases right, y down. '
          'Read the tick marks. Include all visible labelled nodes and only direct undirected edges. '
          'Edges join horizontally or vertically adjacent grid cells. Do not infer indirect edges. '
          'No two nodes occupy the same cell. Use labels A through P. Do not include explanations.')


def parse_json(text):
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text)[:-3].strip()
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError('duplicate JSON key')
            result[k] = v
        return result
    return json.loads(text, object_pairs_hook=unique)


def validate_scene(scene):
    if not isinstance(scene, dict) or set(scene) != {'nodes', 'edges'}:
        raise ValueError('expected nodes and edges only')
    nodes, edges = scene['nodes'], scene['edges']
    if not isinstance(nodes, dict) or not 1 <= len(nodes) <= 16:
        raise ValueError('invalid nodes')
    for name, p in nodes.items():
        if name not in 'ABCDEFGHIJKLMNOP' or len(name) != 1:
            raise ValueError('invalid label')
        if not isinstance(p, list) or len(p) != 2 or any(type(v) is not int or not 0 <= v <= 3 for v in p):
            raise ValueError('invalid coordinate')
    if len({tuple(p) for p in nodes.values()}) != len(nodes):
        raise ValueError('overlapping nodes')
    if not isinstance(edges, list):
        raise ValueError('invalid edges')
    normalized = []
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2 or any(not isinstance(k, str) or k not in nodes for k in edge):
            raise ValueError('invalid endpoint')
        a, b = (nodes[k] for k in edge)
        if sum(abs(x-y) for x, y in zip(a, b)) != 1:
            raise ValueError('edge not grid-adjacent')
        normalized.append(sorted(edge))
    if len({tuple(e) for e in normalized}) != len(normalized):
        raise ValueError('duplicate edge')
    return {'nodes': dict(sorted(nodes.items())), 'edges': sorted(normalized)}


def as_json(scene):
    return json.dumps(validate_scene(scene), separators=(',', ':'), sort_keys=True)


def as_prose(scene):
    scene = validate_scene(scene)
    sentences = ['Coordinates are (column,row), increasing right and down, from 0 to 3.']
    sentences += [f'Node {k} is at ({v[0]},{v[1]}).' for k, v in scene['nodes'].items()]
    sentences += [f'Nodes {a} and {b} are directly connected.' for a, b in scene['edges']]
    sentences += ['There are no other nodes or edges.']
    return ' '.join(sentences)


def parse_prose(text):
    # CPU-only round-trip check of our deterministic template, NOT an AI receiver.
    nodes = {k: [int(x), int(y)] for k, x, y in re.findall(r'Node ([A-P]) is at \((\d),(\d)\)\.', text)}
    edges = [list(pair) for pair in re.findall(r'Nodes ([A-P]) and ([A-P]) are directly connected\.', text)]
    return validate_scene({'nodes': nodes, 'edges': edges})
