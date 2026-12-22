"""Single-question receiver calibration; gated selector evaluation, no new training."""
import argparse,copy,json,time,random
from pathlib import Path
import torch
from channels import parse_json
from local_inference import LocalRunner
from pilot import score,write_json
from selector.data import choose
from selector.protocol import request_packet
from selector.train import Ranker,scorer_for
from selector.references import completion_select,exact_select

def run(a):
    training=json.loads((a.training/'training_summary.json').read_text());m=Ranker();m.load_state_dict(torch.load(training['selected_checkpoint'],map_location='cpu',weights_only=True)['state_dict']);m.eval();scorer=scorer_for(m)
    a.model=a.model_name;a.endpoint='http://127.0.0.1:8000/v1';a.execute=True;a.max_calls=450;a.max_output_tokens=128;a.max_seconds=780
    runner=LocalRunner(a);rows=[]
    def evaluate(task,facts,fmt,policy,phase,original=False):
        values=[]
        for q in task['request']:
            single=dict(task,request=[q]);key=f"{phase}.{task['id']}.{policy}.{fmt}.{q['id']}"
            raw=runner.call(key,request_packet(single,facts,fmt,a.output,key,original))
            try:pred=parse_json(raw);assert isinstance(pred,dict)
            except (ValueError,AssertionError):pred={}
            row={'task':task['id'],'question':q['id'],'phase':phase,'policy':policy,'format':fmt,**score({q['id']:task['answers'][q['id']]},pred)}
            rows.append(row);values.append(row['accuracy'])
        write_json(a.output/'scores.partial.json',rows);return sum(values)/len(values)
    cal=json.loads((a.data/'calibration.json').read_text());values={k:[] for k in ('full','none','direct')}
    for t in cal:
        for policy in values:values[policy].append(evaluate(t,t['facts'] if policy=='full' else [],'json',policy,'calibration',policy=='direct'))
    means={k:sum(v)/len(v) for k,v in values.items()};passed=means['full']>=.8 and means['full']-means['none']>=.15
    write_json(a.output/'calibration.json',{'means':means,'pass':passed,'thresholds':{'full':.8,'gap':.15},'change':'One question per call, same fact content; paired against previous batched calibration. No stronger-model claim.'})
    if passed:
        for t in json.loads((a.data/'test.json').read_text())[:6]:
            fs=t['facts'];qs=t['request']
            sets={p:choose(fs,qs,4,p,random.Random(t['id']),scorer) for p in ('learned','random','greedy_coverage')}
            sets.update(completion=completion_select(fs,qs,4),exact=exact_select(fs,qs,4),full=fs,none=[])
            for policy,selected in sets.items():
                for fmt in ('json','prose'):evaluate(t,selected,fmt,policy,'test')
    result={'status':'completed' if passed else 'receiver_gate_failed','calibration_means':means,'calls':runner.attempts,'rows':rows,'note':'Oracle source facts only. The exact selector is a diagnostic upper bound. No-message/full references are outside budget. Single-query delivery costs more calls; report total costs.'}
    write_json(a.output/'result.json',result)
    meta=json.loads((a.output/'run.json').read_text());meta.update(status='completed',evaluation_status=result['status'],actual_calls=runner.attempts,elapsed_seconds=time.monotonic()-runner.start);write_json(a.output/'run.json',meta)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--training',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model-path',required=True);p.add_argument('--model-name',default='Qwen/Qwen2.5-VL-3B-Instruct');a=p.parse_args();run(a)
