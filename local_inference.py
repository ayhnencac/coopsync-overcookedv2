"""Offline Transformers runner using the existing isolated-agent harness."""
import argparse
import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path

from PIL import Image
from harness import Runner
from pilot import write_json


class LocalRunner(Runner):
    def __init__(self,args):
        super().__init__(args)
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        if torch.cuda.device_count()!=1:
            raise RuntimeError('Expected exactly one allocated visible GPU')
        self.torch=torch
        self.processor=AutoProcessor.from_pretrained(args.model_path,local_files_only=True)
        self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_path,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
            local_files_only=True).to('cuda').eval()
        meta=json.loads((self.out/'run.json').read_text())
        meta.update(mode='real_local_transformers_inference',model_path=args.model_path,
                    torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),
                    slurm_job_id=os.environ.get('SLURM_JOB_ID'))
        write_json(self.out/'run.json',meta)

    def call(self,key,packet):
        call_started=time.monotonic()
        payload={'model':self.args.model,'messages':packet,'max_tokens':self.args.max_output_tokens,'temperature':0}
        data=json.dumps(payload).encode()
        write_json(self.out/(key+'.request.json'),payload)
        if self.attempts>=self.args.max_calls or time.monotonic()-self.start>=self.args.max_seconds:
            raise RuntimeError('Inference budget exhausted')
        self.attempts+=1
        with (self.out/'attempts.jsonl').open('a') as f:
            f.write(json.dumps({'key':key,'attempt':self.attempts,'time':time.time()})+'\n')
        msgs=[];images=[]
        for message in packet:
            content=[]
            for part in message['content']:
                if part['type']=='text':content.append(part)
                else:
                    raw=base64.b64decode(part['image_url']['url'].split(',',1)[1])
                    im=Image.open(io.BytesIO(raw)).convert('RGB')
                    images.append(im);content.append({'type':'image','image':im})
            msgs.append({'role':message['role'],'content':content})
        prompt=self.processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        inputs=self.processor(text=[prompt],images=images or None,padding=True,return_tensors='pt').to('cuda')
        start=time.monotonic()
        with self.torch.inference_mode():
            generated=self.model.generate(**inputs,max_new_tokens=self.args.max_output_tokens,do_sample=False)
        self.torch.cuda.synchronize()
        new=generated[:,inputs['input_ids'].shape[1]:]
        result=self.processor.batch_decode(new,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        write_json(self.out/(key+'.response.json'),{'model':self.args.model,
            'choices':[{'message':{'content':result},'finish_reason':'length' if new.shape[1]>=self.args.max_output_tokens else 'stop'}],
            'usage':{'prompt_tokens':inputs['input_ids'].shape[1],'completion_tokens':new.shape[1],
                     'image_tokens':int((inputs['input_ids']==self.processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum().item()),
                     'total_tokens':inputs['input_ids'].shape[1]+new.shape[1]},
            '_measurement':{'latency_seconds':time.monotonic()-call_started,'generation_seconds':time.monotonic()-start,'request_sha256':hashlib.sha256(data).hexdigest(),
                            'max_allocated_gpu_bytes':self.torch.cuda.max_memory_allocated()}})
        print(json.dumps({'call':key,'attempt':self.attempts,'tokens':new.shape[1],'seconds':round(time.monotonic()-start,2)}),flush=True)
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-path',required=True)
    p.add_argument('--root',type=Path,default=Path('outputs/pilot'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scenes',type=int,choices=[6,24],default=6)
    p.add_argument('--max-seconds',type=int,default=2400)
    a=p.parse_args()
    a.model='Qwen/Qwen2.5-VL-3B-Instruct';a.endpoint='http://127.0.0.1:8000/v1'
    a.execute=True;a.max_calls=7*a.scenes;a.max_output_tokens=1024
    runner=LocalRunner(a)
    try:runner.run()
    except Exception as e:
        meta=json.loads((runner.out/'run.json').read_text())
        meta.update(status='failed',error=str(e),actual_calls=runner.attempts)
        write_json(runner.out/'run.json',meta)
        raise
