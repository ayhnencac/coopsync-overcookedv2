"""Analytic diagnostic baselines; no model imports."""
import itertools
from selector.data import key,gains,symbolic_answers

def exact_select(facts,qs,budget):
    available={key(f):f for f in facts};best=();best_count=-1
    # Each query has one positional support pair or two alternative neighbor facts.
    supports=[]
    for q in qs:
        options=([(('neighbors',q['a']),),(('neighbors',q['b']),)] if q['relation']=='connected' else [(('position',q['a']),('position',q['b']))])
        supports.append([()] + [s for s in options if all(k in available for k in s)])
    for combination in itertools.product(*supports):
        keys=tuple(sorted(set(itertools.chain.from_iterable(combination))))
        if len(keys)>budget:continue
        selected=[available[k] for k in keys];n=len(symbolic_answers(selected,qs))
        if n>best_count or (n==best_count and (len(keys),keys)<(len(best),best)):
            best=keys;best_count=n
    return [available[k] for k in best]

def completion_select(facts,qs,budget):
    chosen=[];remaining=list(facts)
    while remaining and len(chosen)<budget:
        f=max(remaining,key=lambda f:(sum(gains(f,qs,chosen)),len(symbolic_answers(chosen+[f],qs))))
        chosen.append(f);remaining.remove(f)
    return sorted(chosen,key=key)

