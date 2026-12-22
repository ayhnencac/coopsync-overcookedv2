"""Fit one scalar RGB-view fusion weight on one seed, test on the other."""
import argparse
import json
import math
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('first',type=Path)
p.add_argument('second',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
groups=[]
for path in (a.first,a.second):
    group=[json.loads(s) for s in path.read_text().splitlines()]
    assert len(group)==10 and len({r['seed'] for r in group})==1
    groups.append(group)
assert groups[0][0]['seed']!=groups[1][0]['seed']
names=('pick','place','wait')
def predict(row,weight,partner=None):
    own=row['local_only']['probabilities']
    peer=(partner or row['partner_only'])['probabilities']
    values={name:(1-weight)*math.log(max(own[name],1e-9))+
                 weight*math.log(max(peer[name],1e-9)) for name in names}
    return max(names,key=values.get)
def accuracy(group,weight,shuffle=False):
    return sum(predict(row,weight,group[(i+1)%len(group)]['partner_only'] if shuffle else None)
               ==row['reference'] for i,row in enumerate(group))
out=[]
for train_index in (0,1):
    train,test=groups[train_index],groups[1-train_index]
    candidates=[i/20 for i in range(21)]
    best=max(accuracy(train,w) for w in candidates)
    # Prefer the smallest partner reliance when train accuracies tie.
    weight=min(w for w in candidates if accuracy(train,w)==best)
    result={'train_seed':train[0]['seed'],'test_seed':test[0]['seed'],
            'weight':weight,'train_matches':best,'test_matches':accuracy(test,weight),
            'test_local_matches':accuracy(test,0),
            'test_partner_shuffled_matches':accuracy(test,weight,shuffle=True),
            'test_direct_pair_matches':sum(r['paired']['type']==r['reference'] for r in test)}
    out.append(result)
print(json.dumps(out,indent=2))
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(out,indent=2)+'\n')
