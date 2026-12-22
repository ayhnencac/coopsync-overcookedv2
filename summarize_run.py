"""Emit compact derived metrics; raw model payloads remain in the run directory."""
import argparse,json,statistics
from collections import Counter
from pathlib import Path

def summarize(run):
    a=json.loads((run/'analysis.json').read_text());meta=json.loads((run/'run.json').read_text())
    result={k:a[k] for k in ('model','run_status','means','diagram_minus_json')}
    result['run']={k:v for k,v in meta.items() if k not in ('endpoint','model_path')}
    result['by_condition']={}
    costs={c['call']:c for c in a['all_call_costs']}
    for condition in a['means']:
        rows=[r for r in a['rows'] if r['condition']==condition and 'accuracy' in r]
        valid=[r['accuracy'] for r in rows if r['status']=='ok']
        detail={'valid_receiver_mean_accuracy':statistics.mean(valid) if valid else None,
                'statuses':dict(Counter(r['status'] for r in rows)),
                'by_relation':{rel:statistics.mean(r['by_relation'][rel] for r in rows) for rel in ('above','left_of','connected')},
                'by_scene':{r['task']:r['accuracy'] for r in rows}}
        agreement=[r['agreement_with_extracted_graph'] for r in rows if r.get('agreement_with_extracted_graph') is not None]
        detail['mean_agreement_with_extracted_graph']=statistics.mean(agreement) if agreement else None
        detail['supported_queries']=sum(r.get('questions_supported_by_extraction',0) for r in rows)
        totals=Counter();measured=0
        for row in rows:
            keys=[] if row['status']=='invalid_sender_structure' else [row['task']+'.'+condition]
            if condition!='direct_image':keys.append(row['task']+('.sender_prose' if condition=='free_prose' else '.sender_structure'))
            if not all(k in costs for k in keys):continue
            measured+=1
            for key in keys:
                c=costs[key];u=c.get('usage') or {};m=c.get('measurement') or {}
                for name in ('prompt_tokens','completion_tokens','image_tokens'):
                    if name in u:totals[name]+=u[name]
                if 'latency_seconds' in m:totals['latency_seconds']+=m['latency_seconds']
        detail['deployment_cost_totals']=dict(totals);detail['complete_cost_scenes']=measured
        result['by_condition'][condition]=detail
    result['extraction']={'valid_scenes':len(a['extraction']),'scene_metrics':a['extraction']}
    for metric in ('coordinate_recall','edge_precision','edge_recall','edge_f1'):
        vals=[x[metric] for x in a['extraction']]
        result['extraction']['mean_'+metric]=statistics.mean(vals) if vals else None
    result['missing_or_invalid_receiver_values']=sum(r.get('invalid_or_missing',0) for r in a['rows'] if r['status']=='ok')
    result['interpretation_warning']='Shared sender failures are scored zero in operational means. Examine valid scene counts before comparing representations; valid-only means are selection-conditioned.'
    result['actual_calls']=len(costs)
    result['actual_inference_latency_seconds']=sum((c.get('measurement') or {}).get('latency_seconds',0) for c in costs.values())
    result['truncated_calls']=sum(json.loads(f.read_text())['choices'][0].get('finish_reason')=='length' for f in run.glob('*.response.json'))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    print(json.dumps(summarize(args.run),indent=2))
