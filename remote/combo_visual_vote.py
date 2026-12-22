"""Score a shared binary question from one player's own camera."""
import hashlib
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

class VisualVote:
    def __init__(self, path):
        self.processor = AutoProcessor.from_pretrained(path,local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path,torch_dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True).cuda().eval()
        self.cache = {}

    def inspect(self, filename, revise, task='game_2'):
        key = (hashlib.sha256(Path(filename).read_bytes()).digest(),revise,task)
        if key in self.cache:
            return self.cache[key],0
        with Image.open(filename) as source:
            frame = source.convert("RGB")
        question = "Two players are assembling puzzles. Do you see a loose puzzle piece outside a puzzle board that may need passing? Reply only yes or no."
        if task == "cook":
            question = "You are preparing a meal with a teammate. From your own view, would it help if the teammate passed you an ingredient? Reply only yes or no."
        def generate(text):
            messages = [{"role":"user","content":[{"type":"image","image":frame},{"type":"text","text":text}]}]
            prompt = self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inp = self.processor(text=[prompt],images=[frame],return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out = self.model.generate(**inp,max_new_tokens=5,do_sample=False,
                                          return_dict_in_generate=True,output_scores=True)
                confidence = float(out.scores[0].float().softmax(-1).max())
                seq = out.sequences
            return self.processor.decode(seq[0,inp.input_ids.shape[1]:],skip_special_tokens=True).strip(), confidence
        answer, confidence = generate(question)
        reread = revise is True or (revise == "adaptive" and confidence < 0.8)
        if reread:
            answer, _ = generate(question+" Reinspect the tabletop and correct your earlier answer if necessary. Earlier answer: "+answer)
        word = answer.lower().strip(" .,!?")
        if word not in ("yes","no"):
            raise ValueError(f"Unexpected visual vote: {answer!r}")
        self.cache[key] = word == "yes"
        return self.cache[key], 1+int(reread)

    def inspect_pair(self, own_filename, peer_filename, task='game_2'):
        """A channel diagnostic: decide using both private RGB frames, not a text vote."""
        with Image.open(own_filename) as source:
            own = source.convert('RGB')
        with Image.open(peer_filename) as source:
            peer = source.convert('RGB')
        if task == 'cook':
            question = ('Image 1 is your view and image 2 is a teammate-sent RGB view. '
                        'Do you need your teammate to pass an ingredient now? Reply only yes or no.')
        elif task == 'game_2_wait':
            question = ('Image 1 is your view and image 2 is a teammate-sent RGB view. '
                        'Your local planner would wait now. Could searching the other '
                        'passing direction let you pick a useful loose puzzle piece? '
                        'Reply only yes or no.')
        else:
            question = ('Image 1 is your view and image 2 is a teammate-sent RGB view. '
                        'Both players are stuck. Could changing the passing direction help? Reply only yes or no.')
        messages = [{'role':'user','content':[{'type':'image','image':own},
                                             {'type':'image','image':peer},
                                             {'type':'text','text':question}]}]
        prompt = self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inp = self.processor(text=[prompt],images=[own,peer],return_tensors='pt').to('cuda')
        with torch.inference_mode():
            seq = self.model.generate(**inp,max_new_tokens=5,do_sample=False)
        answer = self.processor.decode(seq[0,inp.input_ids.shape[1]:],skip_special_tokens=True).strip().lower().strip(' .,!?')
        if answer not in ('yes','no'):
            raise ValueError(f'Unexpected paired visual vote: {answer!r}')
        return answer == 'yes', 1

if __name__ == "__main__":
    import json
    import sys
    voter = VisualVote(sys.argv[1])
    for line in sys.stdin:
        fields = json.loads(line)
        print(json.dumps(voter.inspect_pair(*fields[1:]) if fields[0] == 'pair' else voter.inspect(*fields)), flush=True)
