"""Generate a fixed-seed fresh split, rejecting any prior scene before evaluation."""
import argparse,hashlib,json,random
from pathlib import Path
from selector.data import facts_from_scene
from pilot import make_task,truth,write_json

def prepare(original_root,out,count=200,seed=20261220):
    out.mkdir(parents=True,exist_ok=False)
    prior=[r for split in ('train','validation','test','calibration') for r in json.loads((original_root/(split+'.json')).read_text())]
    old_hashes={r['scene_hash'] for r in prior};seen=set(old_hashes);rng=random.Random(seed);fresh=[];rejected=0
    while len(fresh)<count:
        scene,qs=make_task(rng,rng.choice((4,8,12)))
        digest=hashlib.sha256(json.dumps(scene,sort_keys=True).encode()).hexdigest()
        if digest in seen:rejected+=1;continue
        seen.add(digest);request=[dict(q,id=f'q{i:02}') for i,q in enumerate(rng.sample(qs,4))]
        fresh.append({'id':f'fresh-{len(fresh):05}','scene_hash':digest,'scene':scene,'request':request,'facts':facts_from_scene(scene),'answers':{q['id']:truth(scene,q) for q in request}})
    assert not old_hashes & {r['scene_hash'] for r in fresh}
    write_json(out/'original.json',json.loads((original_root/'test.json').read_text()));write_json(out/'fresh.json',fresh)
    write_json(out/'manifest.json',{'seed':seed,'count':count,'duplicate_rejections':rejected,'filter':'Scene hash only; no outcome-based rejection','prior_unique_scenes':len(old_hashes)})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.original,a.output)
