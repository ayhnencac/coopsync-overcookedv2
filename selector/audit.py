"""Tie-breaking audit and exact coverage reference. No model retraining."""
import argparse,itertools,json,random
from pathlib import Path
import torch
from pilot import write_json
from selector.data import choose,gains,symbolic_answers,key
from selector.train import Ranker,scorer_for

from selector.references import exact_select,completion_select

def interval(diffs):
    rng=random.Random(71);v=sorted(sum(rng.choices(diffs,k=len(diffs)))/len(diffs) for _ in range(2000))
    return {'mean':sum(diffs)/len(diffs),'scene_bootstrap_95':[v[50],v[1950]]}

def audit(data,training,out):
    out.mkdir(parents=True,exist_ok=False)
    models=[]
    for seed in (11,22,33):
        m=Ranker();m.load_state_dict(torch.load(training/f'seed-{seed}.pt',map_location='cpu',weights_only=True)['state_dict']);m.eval();models.append(scorer_for(m))
    results=[]
    for split in ('original','fresh'):
        tasks=json.loads((data/(split+'.json')).read_text())
        for task in tasks:
            fs=task['facts'];qs=task['request'];value=lambda s:len(symbolic_answers(s,qs))/len(qs)
            for budget in (1,2,4,8):
                learned=[value(choose(fs,qs,budget,'learned',scorer=scorer)) for scorer in models]
                shuffled=[]
                for repeat in range(20):
                    ff=list(fs);random.Random(task['id']+str(repeat)).shuffle(ff)
                    shuffled.append(value(choose(ff,qs,budget,'greedy_coverage')))
                results.append({'split':split,'task':task['id'],'budget':budget,'learned':sum(learned)/3,'learned_seeds':learned,'greedy_original':value(choose(fs,qs,budget,'greedy_coverage')),'greedy_random_ties':sum(shuffled)/20,'greedy_completion_ties':value(completion_select(fs,qs,budget)),'exact':value(exact_select(fs,qs,budget))})
    summaries=[]
    for split in ('original','fresh'):
        for budget in (1,2,4,8):
            rows=[r for r in results if r['split']==split and r['budget']==budget]
            summaries.append({'split':split,'budget':budget,'n':len(rows),'means':{k:sum(r[k] for r in rows)/len(rows) for k in ('learned','greedy_original','greedy_random_ties','greedy_completion_ties','exact')},'paired_learned_minus':{k:interval([r['learned']-r[k] for r in rows]) for k in ('greedy_original','greedy_random_ties','greedy_completion_ties','exact')}})
    write_json(out/'audit.json',{'summary':summaries,'rows':results,'metric':'symbolic answerability, not VLM accuracy','note':'Original test is now developmental; fresh seed fixed before this audit. Three training seeds averaged within each scene.'})
    print(json.dumps(summaries),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--training',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.data,a.training,a.output)
