"""Fixed-budget visual evidence from one partner versus a second local visual read."""
import json
import re
import sys
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

root = Path(sys.argv[1])
model_path = sys.argv[2]
processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16,
    attn_implementation='sdpa', local_files_only=True).to('cuda').eval()

def query(image, text, limit):
    images = [] if image is None else (image if isinstance(image, list) else [image])
    parts = [{'type':'image','image':im} for im in images] + [{'type':'text','text':text}]
    prompt = processor.apply_chat_template([{'role':'user','content':parts}],tokenize=False,add_generation_prompt=True)
    inputs = processor(text=[prompt],images=images or None,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        seq = model.generate(**inputs,max_new_tokens=limit,do_sample=False)
    return processor.decode(seq[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip()

for case in sorted(root.glob('*/case.json')):
    row = json.loads(case.read_text())
    if '--referential' in sys.argv[3:]:
        view = Image.open(case.parent/'view.jpg').convert('RGB')
        options = '\n'.join(f'{chr(65+i)}. {c}' for i,c in enumerate(row['choices']))
        request = ''
        if '--identify' in sys.argv[3:]:
            messages = [('identify',query(view,'Briefly identify the animal.',24))]
        elif '--contrast' in sys.argv[3:]:
            request = query(None,options+'\nAsk the observer about one visual feature that distinguishes the candidates. Use four words or fewer.',12)
            request = request.encode()[:32].decode(errors='ignore')
            reply = query(view,'Briefly identify the animal and answer this question: '+request,24)
            messages = [('contrast',reply)]
        else:
            first = query(view,'Describe the animal briefly to a partner who cannot see it.',32)
            revised = query(view,'Inspect the animal again. Improve this description for identification: '+first,32)
            messages = [('one',first),('two',revised),('silent','')]
        for method, draft in messages:
            packet = draft.encode()[:96-len(request.encode())].decode(errors='ignore')
            if request:
                options += '\nYour prior question: '+request
            response = query(None,options+'\nPartner observation: '+packet+'\nWhich definition matches? Answer only A through F.',4)
            letter = re.match(r'^([A-F])\b',response)
            correct = bool(letter and ord(letter[1])-65 == row['target'])
            print(json.dumps(dict(id=row['id'],method=method,bytes=len(request.encode())+len(packet.encode()),request=request,packet=packet,response=response,correct=correct)),flush=True)
        continue
    a,b = [Image.open(case.parent/f'image_{i}.img').convert('RGB') for i in [1,2]]
    prompt = row['question']+'\n'+'\n'.join(f'{chr(65+i)}. {c}' for i,c in enumerate(row['choices']))
    if '--joint' in sys.argv[3:]:
        response = query([a,b],prompt+'\nAnswer only A, B, C or D.',4)
        letter = re.match(r'^([A-D])\b',response)
        correct = bool(letter and row['choices'][ord(letter[1])-65]==row['ground_truth'])
        print(json.dumps(dict(id=row['id'],method='joint',response=response,correct=correct)),flush=True)
        continue
    instruction = prompt+'\nYou see only image 2. Describe evidence for the partner who sees image 1.'
    request = ''
    if '--ask' in sys.argv[3:]:
        request = query(a, prompt+'\nYou see only image 1. Ask your partner about one missing visual detail in at most four words.',12)
        request = request.encode()[:32].decode(errors='ignore')
        reply = query(b,instruction+'\nYour partner asks: '+request+'\nReply briefly with what you see.',24)
        messages = [('ask', reply)]
    else:
        first = query(b,instruction,32)
        second = query(b,instruction+'\nInspect image 2 again and correct or refine this draft: '+first,32)
        messages = [('one',first),('two',second),('silent','')]
    for method,msg in messages:
        packet = msg.encode()[:96-len(request.encode())].decode(errors='ignore')
        if request:
            prompt += '\nYour prior question: '+request
        response = query(a,prompt+'\nYou see image 1. Partner evidence: '+packet+'\nAnswer only A, B, C or D.',4)
        letter = re.match(r'^([A-D])\b',response)
        correct = bool(letter and row['choices'][ord(letter[1])-65]==row['ground_truth'])
        print(json.dumps(dict(id=row['id'],method=method,request=request,packet=packet,bytes=len(request.encode())+len(packet.encode()),response=response,correct=correct)),flush=True)
