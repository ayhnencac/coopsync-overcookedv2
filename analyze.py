"""Evaluate saved endpoint outputs after inference, never inside agent contexts."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from channels import parse_json
from pilot import score, truth, write_json

CONDITIONS = ['free_prose', 'json', 'matched_prose', 'diagram', 'direct_image']


def paired_interval(differences, seed=7, draws=2000):
    if not differences:
        return None
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(draws))
    return {'mean_difference': sum(differences)/len(differences),
            'bootstrap_95_percentile': [samples[int(.025*draws)], samples[int(.975*draws)]],
            'unit': 'scene', 'n_scenes': len(differences), 'exploratory_only': True}


def analyze(root, run):
    meta = json.loads((run/'run.json').read_text())
    if meta['mode'] == 'packet_preparation_only':
        return {'status': 'not_run', 'reason': 'Observation packets only; no inference.', 'model_results': None}
    tasks = json.loads((run/'tasks.json').read_text())
    rows, extraction = [], []
    for task in tasks:
        tid = task['task_id']
        private = json.loads((root/tid/'private.json').read_text())
        qs = json.loads((root/tid/'receiver.json').read_text())['questions']
        expected = private['answers']
        graph_path = run/(tid+'.extracted.json')
        predicted_graph = json.loads(graph_path.read_text()) if graph_path.exists() else None
        if predicted_graph:
            true_edges = {tuple(e) for e in private['scene']['edges']}
            pred_edges = {tuple(e) for e in predicted_graph['edges']}
            denom = len(true_edges)+len(pred_edges)
            extraction.append({'task': tid,
                'coordinate_recall': sum(predicted_graph['nodes'].get(k) == v for k,v in private['scene']['nodes'].items()) / len(private['scene']['nodes']),
                'edge_recall':len(true_edges & pred_edges)/len(true_edges) if true_edges else 1.0,
                'edge_precision':len(true_edges & pred_edges)/len(pred_edges) if pred_edges else (1.0 if not true_edges else 0.0),
                'edge_f1': 2*len(true_edges & pred_edges)/denom if denom else 1.0})
        for condition in CONDITIONS:
            file = run/(tid+'.'+condition+'.response.json')
            failure = (run/(tid+'.structure_failure.json')).exists() and condition in {'json','matched_prose','diagram'}
            if not file.exists() and not failure:
                rows.append({'task':tid,'condition':condition,'status':'not_run'})
                continue
            predicted, usage, latency = {}, None, None
            status = 'invalid_sender_structure' if failure else 'ok'
            if file.exists():
                response = json.loads(file.read_text())
                usage = response.get('usage')
                latency = response.get('_measurement',{}).get('latency_seconds')
                try:
                    predicted = parse_json(response['choices'][0]['message']['content'])
                    if not isinstance(predicted, dict):
                        raise ValueError('answer is not an object')
                except (ValueError,TypeError,KeyError):
                    predicted, status = {}, 'invalid_receiver_output'
            row = {'task':tid,'condition':condition,'status':status,'nodes':task['nodes'],
                   **score(expected,predicted),'usage':usage,'receiver_latency_seconds':latency}
            row['by_relation'] = {r:score({q['id']:expected[q['id']] for q in qs if q['relation']==r}, predicted)['accuracy']
                                  for r in {'left_of','above','connected'}}
            if predicted_graph and condition in {'json','matched_prose','diagram'}:
                implied = {q['id']:truth(predicted_graph,q) for q in qs
                           if q['a'] in predicted_graph['nodes'] and q['b'] in predicted_graph['nodes']}
                row['questions_supported_by_extraction'] = len(implied)
                row['agreement_with_extracted_graph'] = score(implied,predicted)['accuracy'] if implied else None
            rows.append(row)
    means = {}
    for condition in CONDITIONS:
        vals = [r['accuracy'] for r in rows if r['condition']==condition and 'accuracy' in r]
        means[condition] = {'evaluated_scenes':len(vals), 'mean_accuracy':sum(vals)/len(vals) if vals else None,
                            'not_run_scenes':len(tasks)-len(vals)}
    paired = defaultdict(dict)
    for row in rows:
        if 'accuracy' in row:
            paired[row['task']][row['condition']] = row['accuracy']
    diffs = [v['diagram']-v['json'] for v in paired.values() if 'diagram' in v and 'json' in v]
    costs=[]
    for f in sorted(run.glob('*.response.json')):
        response=json.loads(f.read_text())
        costs.append({'call':f.name.removesuffix('.response.json'),'usage':response.get('usage'),
                      'measurement':response.get('_measurement')})
    return {'status':meta['mode'], 'model':meta['model'], 'run_status':meta['status'],
            'means':means,'diagram_minus_json':paired_interval(diffs), 'extraction':extraction,'rows':rows,
            'all_call_costs':costs,
            'warning':'Fixture tests are NOT model results. Six scenes support feasibility inspection only. Per-row costs are receiver-only; all_call_costs includes sender calls. Missing usage is unknown, never zero. Structured sender cost must be charged to each channel for deployment comparisons, despite cached research execution.'}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('outputs/pilot'))
    p.add_argument('--run',type=Path,required=True)
    a=p.parse_args()
    result=analyze(a.root,a.run)
    write_json(a.run/'analysis.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in {'rows','extraction'}},indent=2))
