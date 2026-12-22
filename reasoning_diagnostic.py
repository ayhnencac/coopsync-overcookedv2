"""Post-pilot ablation: structured rationale before answers; same questions/images."""
import argparse,json,time
from pathlib import Path
from channels import as_json,parse_json
from harness import select_tasks,receiver_request
from local_inference import LocalRunner
from pilot import score,write_json

class ReasoningDiagnostic(LocalRunner):
    def run(self):
        tasks=select_tasks(self.args.root,6);write_json(self.out/'tasks.json',tasks);rows=[]
        for task in tasks:
            tid=task['task_id'];folder=self.args.root/tid
            private=json.loads((folder/'private.json').read_text())
            for condition,content,picture in [('oracle_json',as_json(private['scene']),None),('direct_image','Direct visual access reference.',folder/'sender.png')]:
                packet=receiver_request(folder,content,picture)
                instruction=packet[0]['content'][0]['text']
                instruction=instruction.replace('Return a JSON object mapping every question id to true or false.', 'Return only one JSON object with keys "reasoning" and "answers", in that order. In "reasoning", briefly work through each question using the coordinates or direct edges before deciding. In "answers", map every question id to true or false. For each question, evaluate whether node a has the stated relation to node b.')
                packet[0]['content'][0]['text']=instruction
                raw=self.call(tid+'.'+condition,packet)
                try:
                    output=parse_json(raw);pred=output['answers'];assert isinstance(pred,dict)
                except (ValueError,AssertionError,KeyError,TypeError):pred={}
                rows.append({'task':tid,'condition':condition,**score(private['answers'],pred)})
        meta=json.loads((self.out/'run.json').read_text());meta.update(status='completed',actual_calls=self.attempts,scenes=6,elapsed_seconds=time.monotonic()-self.start,protocol='post-pilot prompt calibration: rationale-first JSON, explicit argument order, 2048 output tokens; not held-out; bundled intervention')
        write_json(self.out/'run.json',meta)
        result={'run':meta,'means':{c:sum(r['accuracy'] for r in rows if r['condition']==c)/6 for c in ('oracle_json','direct_image')},'rows':rows,'truncated_calls':sum(json.loads(f.read_text())['choices'][0].get('finish_reason')=='length' for f in self.out.glob('*.response.json'))}
        write_json(self.out/'diagnostic_summary.json',result);print(json.dumps({'means':result['means']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-path',required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.model='Qwen/Qwen2.5-VL-3B-Instruct';a.endpoint='http://127.0.0.1:8000/v1';a.execute=True;a.max_calls=12;a.max_output_tokens=2048;a.max_seconds=600
    runner=ReasoningDiagnostic(a)
    try:runner.run()
    except Exception as e:
        meta=json.loads((runner.out/'run.json').read_text());meta.update(status='failed',error=str(e),actual_calls=runner.attempts);write_json(runner.out/'run.json',meta);raise
