"""Create a six-description adaptation using public exemplar images of official classes."""
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(sys.argv[1])
descriptions = [line.split(',',2) for line in (root/'descriptions.csv').read_text().splitlines()]
files = [entry['path'] for entry in json.loads((root/'tree.json').read_text())['tree']]
def prepare(row):
    idx,name,description = row
    paths = [f for f in files if f.endswith('_'+name+'.JPEG')]
    if len(paths)!=1:
        return None
    candidates = random.Random(42+int(idx)).sample([d for d in descriptions if d!=row],5)+[row]
    random.Random(100+int(idx)).shuffle(candidates)
    folder = root/'cases'/idx
    folder.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen('https://raw.githubusercontent.com/EliSchwartz/imagenet-sample-images/master/'+paths[0],timeout=30) as response:
        (folder/'view.jpg').write_bytes(response.read())
    (folder/'case.json').write_text(json.dumps(dict(id=int(idx),choices=[d[2] for d in candidates],
        target=candidates.index(row),source=paths[0])))
    return name
with ThreadPoolExecutor(6) as pool:
    print([name for name in pool.map(prepare,descriptions) if name])
