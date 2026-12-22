"""Frozen VLM calibration and gated held-out comparisons; no fine-tuning."""
import argparse,json,random,time
from pathlib import Path
import torch
from channels import SCHEMA,parse_json,validate_scene
from harness import messages
from local_inference import LocalRunner
from pilot import render,score,write_json
from selector.data import choose,to_prose,render_facts,facts_from_scene
from selector.train import Ranker,scorer_for

from selector.protocol import request_packet

def run(args):
    trainmeta=json.loads((args.training/'training_summary.json').read_text());model=Ranker();model.load_state_dict(torch.load(trainmeta['selected_checkpoint'],map_location='cpu',weights_only=True)['state_dict']);model.eval();scorer=scorer_for(model)
    args.model='Qwen/Qwen2.5-VL-3B-Instruct';args.endpoint='http://127.0.0.1:8000/v1';args.execute=True;args.max_calls=384;args.max_output_tokens=512;args.max_seconds=1800
    runner=LocalRunner(args);out=args.output;rows=[];failures=[]
    def call(task,facts,representation,key,original=False,**labels):
        packet=request_packet(task,facts,representation,out,key,original)
        answer=runner.call(key,packet)
        try:pred=parse_json(answer);assert isinstance(pred,dict)
        except (ValueError,AssertionError):pred={}
        response=json.loads((out/(key+'.response.json')).read_text())
        row={'task':task['id'],'representation':representation,'facts_sent':len(facts),'canonical_fact_json_bytes':len(json.dumps(facts).encode()),**labels,**score(task['answers'],pred),'usage':response['usage'],'measurement':response['_measurement']}
        rows.append(row);write_json(out/'scores.partial.json',rows);return row['accuracy']
    cal=json.loads((args.data/'calibration.json').read_text());cal_scores={'full_json':[],'no_message':[],'direct_image':[]}
    for task in cal:
        for condition in cal_scores:
            facts=task['facts'] if condition=='full_json' else []
            cal_scores[condition].append(call(task,facts,'json',task['id']+'.'+condition,original=condition=='direct_image',phase='calibration',policy=condition,source='oracle'))
    means={k:sum(v)/len(v) for k,v in cal_scores.items()}
    gate={'means':means,'full_json_threshold':.8,'required_gap_over_no_message':.15,'direct_image_threshold_for_visual_sender':.75,'oracle_pass':means['full_json']>=.8 and means['full_json']-means['no_message']>=.15,'visual_sender_pass':means['direct_image']>=.75}
    write_json(out/'calibration.json',gate)
    if gate['oracle_pass']:
        tests=json.loads((args.data/'test.json').read_text())[:args.eval_scenes]
        for task in tests:
            for condition in ('full_json','no_message','direct_image'):
                call(task,task['facts'] if condition=='full_json' else [],'json',task['id']+'.'+condition,original=condition=='direct_image',phase='test',policy=condition,source='oracle')
            sources={'oracle':task['facts']}
            if gate['visual_sender_pass']:
                picture=out/(task['id']+'.sender.png');render(task['scene'],picture)
                # The request is known in the two-turn protocol; this extractor deliberately
                # extracts all facts. Only the selector is request-conditioned and trained.
                raw=runner.call(task['id']+'.sender',messages(SCHEMA,picture))
                try:sources['visual_sender']=facts_from_scene(validate_scene(parse_json(raw)))
                except (ValueError,TypeError,KeyError) as error:failures.append({'task':task['id'],'error':str(error)})
            for source,facts in sources.items():
                for budget in (2,4):
                    for policy in ('learned','random','frequency','greedy_coverage'):
                        chosen=choose(facts,task['request'],budget,policy,random.Random(task['id']+str(budget)),scorer)
                        for representation in ('json','prose','diagram'):
                            key=f"{task['id']}.{source}.{budget}.{policy}.{representation}"
                            call(task,chosen,representation,key,phase='test',policy=policy,source=source,budget_facts=budget)
    result={'status':'completed' if gate['oracle_pass'] else 'receiver_gate_failed','calibration':gate,'actual_calls':runner.attempts,'rows':rows,'sender_failures':failures,'warning':'Training uses analytic coverage labels, not these VLM scores. Oracle and visual-sender conditions are separate. Facts are equal-count budgets, NOT equal tokens. Diagram contains known positions plus complete adjacency cards. Visual-sender schema failures must be reported, not silently excluded.'}
    write_json(out/'evaluation.json',result)
    meta=json.loads((out/'run.json').read_text());meta.update(status='completed',actual_calls=runner.attempts,elapsed_seconds=time.monotonic()-runner.start,evaluation_status=result['status']);write_json(out/'run.json',meta)
    print(json.dumps({'evaluation_status':result['status'],'calibration':gate,'actual_calls':runner.attempts}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--training',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model-path',required=True);p.add_argument('--eval-scenes',type=int,default=6);a=p.parse_args()
    if not 1<=a.eval_scenes<=6:p.error('Bounded run supports 1..6 held-out VLM scenes')
    run(a)
