"""Validate RGB request/reply datasets and preserve the frozen seed split."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from PIL import Image

p=argparse.ArgumentParser()
p.add_argument('runtime',type=Path)
p.add_argument('--output',type=Path)
a=p.parse_args()
split=json.loads((a.runtime/'teamcraft_seed_split.json').read_text())['splits']
expected={name:{int(row['seed']) for row in rows} for name,rows in split.items()}
by_seed=defaultdict(list)
for path in a.runtime.glob('output-*/visual_pairs.json'):
    data=json.loads(path.read_text())
    by_seed[int(data['seed'])].append((path,data))
result={'splits':{},'missing':{},'duplicate_seed_manifests':{}}
for name,seeds in expected.items():
    records=[]
    missing=[]
    for seed in sorted(seeds):
        candidates=by_seed.get(seed,[])
        if not candidates:
            missing.append(seed)
            continue
        if len(candidates)>1:
            result['duplicate_seed_manifests'][seed]=[str(path) for path,_ in candidates]
        # The most recent complete capture is selected; duplicate seeds never
        # cross split boundaries because the frozen split is keyed by seed.
        path,data=max(candidates,key=lambda item:item[0].stat().st_mtime)
        config_path=a.runtime.parent/'teamcraft/tasks/task_build/configure'/f'{seed}.json'
        config=json.loads(config_path.read_text())
        variants=config['variants_config']
        cx,cy,cz=config['center_position']
        hashes=set()
        for row in data['eligible_rows']:
            assert row['seed']==seed and row['receiver_goal_views']==0
            index=row['index']
            assert row['material']==variants['block_type'][index]
            x,y,z=variants['placement_shape'][index]
            assert row['coordinate']==[cx-1+x,cy+y,cz-1+z]
            assert config['bot2']['inventory'].get(row['material'],0)>0
            assert row['consistent_pixels']>=100
            assert row['restore_changed_pixels']<=100
            assert row['request_bytes']+row['reply_bytes']<=16000
            x0,y0,x1,y1=row['reply_box']
            assert 0<=x0<x1<=640 and 0<=y0<y1<=480
            assert x1-x0==y1-y0==160
            for field,size in [('request_rgb',(160,160)),
                               ('oracle_reply_rgb',(160,160)),
                               ('sender_goal_rgb',(640,480))]:
                image=Path(row[field])
                assert image.is_file(),image
                with Image.open(image) as im:
                    assert im.size==size
                    assert any(high>low for low,high in im.convert('RGB').getextrema())
            hashes.add(hashlib.sha256(Path(row['request_rgb']).read_bytes()).hexdigest())
            assert Path(row['request_rgb']).stat().st_size==row['request_bytes']
            assert Path(row['oracle_reply_rgb']).stat().st_size==row['reply_bytes']
            records.append(row)
        assert len(hashes)==len(data['eligible_rows']), (seed,'duplicate request frames')
    result['splits'][name]=records
    result['missing'][name]=missing
output=a.output or a.runtime/'visual_pair_manifest.json'
output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'output':str(output),'rows':{k:len(v) for k,v in result['splits'].items()},
                  'scenes':{k:len({r['seed'] for r in v}) for k,v in result['splits'].items()},
                  'missing':result['missing'],'duplicates':result['duplicate_seed_manifests']}))
