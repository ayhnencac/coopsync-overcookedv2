"""Pure Python task, observation, and supervision definitions (no model imports)."""
import hashlib,itertools,json,random
from pathlib import Path
from pilot import make_task,truth,write_json

RELATIONS=('left_of','above','connected')

def facts_from_scene(scene):
    facts=[]
    for node,xy in sorted(scene['nodes'].items()):
        facts.append({'kind':'position','node':node,'xy':list(xy)})
        neighbors=sorted(b if a==node else a for a,b in scene['edges'] if node in (a,b))
        facts.append({'kind':'neighbors','node':node,'neighbors':neighbors})
    return facts

def key(fact):return (fact['kind'],fact['node'])

def coverage(facts,q):
    kind='neighbors' if q['relation']=='connected' else 'position'
    have={key(f) for f in facts}
    a=(kind,q['a']) in have;b=(kind,q['b']) in have
    return float(a or b) if kind=='neighbors' else (int(a)+int(b))/2

def features(fact,q,selected):
    """No coordinates, edge values, answer labels or privileged confidence enter the policy."""
    kind='neighbors' if q['relation']=='connected' else 'position'
    have={key(f) for f in selected}
    return [float(fact['kind']==k) for k in ('position','neighbors')]+[float(q['relation']==r) for r in RELATIONS]+[float(fact['node']==q[x]) for x in ('a','b')]+[float((kind,q[x]) in have) for x in ('a','b')]

def gains(fact,queries,selected):
    return [coverage(selected+[fact],q)-coverage(selected,q) for q in queries]

def choose(facts,queries,budget,policy,rng=None,scorer=None):
    """All policies see the same candidate metadata and request; no answer access."""
    selected=[];remaining=list(facts);rng=rng or random.Random(0)
    while remaining and len(selected)<budget:
        if policy=='random':i=rng.randrange(len(remaining))
        elif policy=='fixed':i=0
        else:
            if policy=='learned':scores=scorer([[features(f,q,selected) for q in queries] for f in remaining])
            elif policy=='greedy_coverage':scores=[sum(gains(f,queries,selected)) for f in remaining]
            elif policy=='frequency':
                scores=[sum(f['node'] in (q['a'],q['b']) and f['kind']==('neighbors' if q['relation']=='connected' else 'position') for q in queries) for f in remaining]
            else:raise ValueError(policy)
            i=max(range(len(remaining)),key=lambda j:scores[j])
        selected.append(remaining.pop(i))
    # Canonical serialization prevents a policy's ranking order acting as an extra message.
    return sorted(selected,key=key)

def symbolic_answers(facts,queries):
    """Diagnostic decoder, NOT a language model; abstains on missing information."""
    have={key(f):f for f in facts};out={}
    for q in queries:
        a,b=q['a'],q['b']
        if q['relation']=='connected':
            if ('neighbors',a) in have:out[q['id']]=b in have['neighbors',a]['neighbors']
            elif ('neighbors',b) in have:out[q['id']]=a in have['neighbors',b]['neighbors']
        elif ('position',a) in have and ('position',b) in have:
            index=0 if q['relation']=='left_of' else 1
            out[q['id']]=have['position',a]['xy'][index]<have['position',b]['xy'][index]
    return out

def to_prose(facts):
    rows=[]
    for f in sorted(facts,key=key):
        if f['kind']=='position':rows.append(f"Node {f['node']} has x={f['xy'][0]}, y={f['xy'][1]}.")
        else:rows.append(f"The complete direct-neighbor list of {f['node']} is: {', '.join(f['neighbors']) or '(empty)' }.")
    return ' '.join(rows)

def render_facts(facts,path):
    """Known positions on a grid plus complete adjacency-list cards; no inferred facts."""
    from PIL import Image,ImageDraw,ImageFont
    im=Image.new('RGB',(800,800),'white');d=ImageDraw.Draw(im);font=ImageFont.load_default(size=18)
    d.text((15,15),'Known positions: x right, y down',font=font,fill='black')
    d.text((410,15),'Complete direct-neighbor lists',font=font,fill='black')
    d.text((15,750),'Unlisted facts are unknown. No extra nodes or edges are implied.',font=font,fill='black')
    for i in range(4):
        d.text((65+90*i,45),str(i),font=font,fill='black');d.text((15,85+90*i),str(i),font=font,fill='black')
    row=0
    for f in sorted(facts,key=key):
        if f['kind']=='position':
            x,y=(70+90*f['xy'][0],95+90*f['xy'][1]);d.ellipse((x-18,y-18,x+18,y+18),fill='#dbeafe',outline='black');d.text((x,y),f['node'],anchor='mm',font=font,fill='black')
        else:
            d.text((410,65+36*row),f"{f['node']}: {{{', '.join(f['neighbors'])}}}",font=font,fill='black');row+=1
    im.save(path)

def make_splits(root,sizes=(2000,200,200,6),seed=20261210):
    root=Path(root);seen=set();manifest={}
    for split,count in zip(('train','validation','test','calibration'),sizes):
        rng=random.Random(seed+1000*len(manifest));rows=[]
        while len(rows)<count:
            scene,qs=make_task(rng,rng.choice((4,8,12)))
            # Deduplicate scene content globally before assigning query requests.
            digest=hashlib.sha256(json.dumps(scene,sort_keys=True).encode()).hexdigest()
            if digest in seen:continue
            seen.add(digest)
            chosen=rng.sample(qs,4)
            # Full request is the explicit first communication turn, not hidden from selector.
            chosen=[dict(q,id=f'q{i:02}') for i,q in enumerate(chosen)]
            rows.append({'id':f'{split}-{len(rows):05}','scene_hash':digest,'scene':scene,'request':chosen,'facts':facts_from_scene(scene),'answers':{q['id']:truth(scene,q) for q in chosen}})
        write_json(root/(split+'.json'),rows);manifest[split]={'count':count,'seed':seed+1000*(len(manifest)),'sha256':hashlib.sha256((root/(split+'.json')).read_bytes()).hexdigest()}
    write_json(root/'manifest.json',manifest)
    return manifest
