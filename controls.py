"""Explicit oracle/question-only MODEL diagnostics, separate from blind sender runs."""
import argparse,json,time
from pathlib import Path
from channels import as_json,as_prose,parse_json
from harness import select_tasks,receiver_request
from pilot import score,write_json
from local_inference import LocalRunner

class Controls(LocalRunner):
    def run(self):
        tasks=select_tasks(self.args.root,6);write_json(self.out/'tasks.json',tasks)
        rows=[]
        for task in tasks:
            tid=task['task_id'];folder=self.args.root/tid
            # Oracle diagnostics ONLY: explicitly access evaluator data here.
            private=json.loads((folder/'private.json').read_text())
            for condition,message in [('oracle_json',as_json(private['scene'])),('oracle_prose',as_prose(private['scene'])),('no_message','No scene information is available.')]:
                raw=self.call(tid+'.'+condition,receiver_request(folder,message))
                try:pred=parse_json(raw);assert isinstance(pred,dict)
                except (ValueError,AssertionError):pred={}
                qs=json.loads((folder/'receiver.json').read_text())['questions']
                row={'task':tid,'condition':condition,**score(private['answers'],pred)}
                row['by_relation']={r:score({q['id']:private['answers'][q['id']] for q in qs if q['relation']==r},pred)['accuracy'] for r in ('left_of','above','connected')}
                rows.append(row)
        means={c:sum(r['accuracy'] for r in rows if r['condition']==c)/6 for c in ('oracle_json','oracle_prose','no_message')}
        meta=json.loads((self.out/'run.json').read_text());meta.update(status='completed',actual_calls=self.attempts,scenes=6,elapsed_seconds=time.monotonic()-self.start,protocol='post-pilot diagnostic; oracle access explicit; not held-out')
        write_json(self.out/'run.json',meta)
        write_json(self.out/'control_summary.json',{'run':meta,'means':means,'rows':rows})
        print(json.dumps({'means':means,'calls':self.attempts}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-path',required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.model='Qwen/Qwen2.5-VL-3B-Instruct';a.endpoint='http://127.0.0.1:8000/v1';a.execute=True;a.max_calls=18;a.max_output_tokens=1024;a.max_seconds=600
    runner=Controls(a)
    try:runner.run()
    except Exception as e:
        meta=json.loads((runner.out/'run.json').read_text());meta.update(status='failed',error=str(e),actual_calls=runner.attempts);write_json(runner.out/'run.json',meta);raise
