"""Supervised imitation of marginal fact coverage; no VLM reward or answer leakage."""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from pilot import write_json
from selector.data import features,gains,choose,coverage,symbolic_answers

class Ranker(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(9,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1),nn.Sigmoid())
    def forward(self,x):return self.net(x).squeeze(-1)

def training_arrays(rows,seed,states=3):
    rng=random.Random(seed);xs=[];ys=[]
    for task in rows:
        facts=task['facts'];qs=task['request']
        for state in range(states):
            selected=[] if state==0 else rng.sample(facts,rng.randrange(min(8,len(facts))+1))
            for f in facts:
                if f in selected:continue
                xs.extend(features(f,q,selected) for q in qs);ys.extend(gains(f,qs,selected))
    return torch.tensor(xs,dtype=torch.float32),torch.tensor(ys,dtype=torch.float32)

def scorer_for(model):
    def scorer(array):
        with torch.inference_mode():return model(torch.tensor(array,dtype=torch.float32)).sum(-1).tolist()
    return scorer

def evaluate_structural(model,rows,seed):
    scorer=scorer_for(model);results=[]
    for task in rows:
        for budget in (1,2,4,8):
            for policy in ('learned','random','fixed','frequency','greedy_coverage','full_reference','no_message'):
                # Repeat random baseline five times; all models share identical random draws.
                repeats=5 if policy=='random' else 1
                vals=[];coverage_vals=[]
                for repeat in range(repeats):
                    selected=(task['facts'] if policy=='full_reference' else [] if policy=='no_message' else choose(task['facts'],task['request'],budget,policy,random.Random(task['id']+str(budget)+str(repeat)),scorer))
                    answered=symbolic_answers(selected,task['request'])
                    vals.append(len(answered)/len(task['request']))
                    coverage_vals.append(sum(coverage(selected,q) for q in task['request'])/len(task['request']))
                    assert all(task['answers'][k]==v for k,v in answered.items())
                results.append({'task':task['id'],'seed':seed,'budget_facts':budget,'policy':policy,'facts_sent':len(selected),'answerable_fraction':sum(vals)/repeats,'partial_coverage':sum(coverage_vals)/repeats})
    summary=[]
    for budget in (1,2,4,8):
        for policy in ('learned','random','fixed','frequency','greedy_coverage','full_reference','no_message'):
            group=[r for r in results if r['budget_facts']==budget and r['policy']==policy]
            summary.append({'budget_facts':budget,'policy':policy,'answerable_fraction':sum(r['answerable_fraction'] for r in group)/len(group),'partial_coverage':sum(r['partial_coverage'] for r in group)/len(group)})
    return {'warning':'Symbolic diagnostics, NOT VLM answer accuracy. Greedy coverage is the privileged analytic teacher, not a global optimum.','summary':summary,'rows':results}

def train(data,out,device='cpu',epochs=20,seeds=(11,22,33)):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    rows={split:json.loads((Path(data)/(split+'.json')).read_text()) for split in ('train','validation','test')}
    x,y=training_arrays(rows['train'],191);vx,vy=training_arrays(rows['validation'],192)
    device=torch.device(device);x=x.to(device);y=y.to(device);vx=vx.to(device);vy=vy.to(device)
    runs=[]
    for seed in seeds:
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        model=Ranker().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
        best=float('inf');history=[];start=time.monotonic();checkpoint=out/f'seed-{seed}.pt'
        for epoch in range(epochs):
            model.train();order=torch.randperm(len(x),device=device);total=0
            for ids in order.split(4096):
                optimizer.zero_grad(set_to_none=True);loss=nn.functional.mse_loss(model(x[ids]),y[ids]);loss.backward();optimizer.step();total+=loss.item()*len(ids)
            model.eval()
            with torch.inference_mode():val=nn.functional.mse_loss(model(vx),vy).item()
            history.append({'epoch':epoch+1,'train_mse':total/len(x),'validation_mse':val})
            if val<best:
                best=val;torch.save({'state_dict':model.state_dict(),'seed':seed,'epoch':epoch+1,'validation_mse':val,'feature_schema':'kind2_relation3_match2_selected2','target':'marginal coverage, not answer correctness'},checkpoint)
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True);cpu_model=Ranker();cpu_model.load_state_dict(saved['state_dict']);cpu_model.eval()
        report=evaluate_structural(cpu_model,rows['test'],seed);write_json(out/f'structural-{seed}.json',report)
        run={'seed':seed,'best_validation_mse':best,'checkpoint':str(checkpoint.resolve()),'epochs':history,'elapsed_seconds':time.monotonic()-start};runs.append(run);write_json(out/f'train-{seed}.json',run)
        print(json.dumps({'seed':seed,'validation_mse':best,'parameter_count':sum(p.numel() for p in cpu_model.parameters())}),flush=True)
    best_run=min(runs,key=lambda r:r['best_validation_mse'])
    result={'status':'completed','device':str(device),'training_pairs':len(x),'validation_pairs':len(vx),'runs':runs,'selected_checkpoint':best_run['checkpoint'],'selection':'minimum validation MSE, never test score','supervision':'analytic per-query marginal coverage','model':'9-32-16-1 MLP shared across query/fact pairs; scores summed over request'}
    write_json(out/'training_summary.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--epochs',type=int,default=20);p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);a=p.parse_args();train(a.data,a.output,a.device,a.epochs,a.seeds)
