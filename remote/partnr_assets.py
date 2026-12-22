"""Fetch a pinned, scene-specific HSSD manifest into persistent storage."""
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(sys.argv[1])
revision = 'bdc2c6c1e2e96e5ab690e9a8555ebf1a16d39632'
def fetch(name):
    dest = root/name
    if dest.is_file() and dest.stat().st_size:
        return
    dest.parent.mkdir(exist_ok=True,parents=True)
    temp = dest.with_name(dest.name+'.fetching')
    for attempt in range(3):
        try:
            url = f'https://huggingface.co/datasets/hssd/hssd-hab/resolve/{revision}/{name}'
            with urllib.request.urlopen(url,timeout=20) as response, temp.open('wb') as f:
                while chunk := response.read(1<<18):
                    f.write(chunk)
                if response.headers.get('Content-Length') and f.tell()!=int(response.headers['Content-Length']):
                    raise IOError('incomplete response')
            temp.replace(dest)
            return
        except OSError as exc:
            if attempt==2:
                print(name,type(exc).__name__,flush=True)
            else:
                time.sleep(1+attempt)
with ThreadPoolExecutor(4) as workers:
    list(workers.map(fetch,(root/'scene-files.txt').read_text().splitlines()[6:]))
