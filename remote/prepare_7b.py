"""Download official Qwen ModelScope files on verified persistent Ceph, without GPU."""
import concurrent.futures,hashlib,json,os,subprocess,urllib.parse
from pathlib import Path
root=Path('/home/hjh/interactive-ai-comm');dest=root/'models/Qwen2.5-VL-7B-Instruct'
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip()=='ceph'
v=os.statvfs(root);assert v.f_bavail*v.f_frsize>40*1024**3
for name,relative in {'TMPDIR':'tmp','XDG_CACHE_HOME':'cache','HF_HOME':'hf','PYTHONPYCACHEPREFIX':'cache/pycache'}.items():os.environ[name]=str(root/relative)
dest.mkdir(parents=True,exist_ok=True)
base='https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-VL-7B-Instruct/'
metadata=dest/'repository-manifest.json'
subprocess.run(['curl','--fail','-L','--retry','2','--max-time','60','-sS',base+'repo/files?Revision=master&Recursive=true','-o',str(metadata)],check=True)
files=json.loads(metadata.read_text())['Data']['Files']
files=[f for f in files if f['Type']=='blob' and (f['Path'].endswith(('.json','.txt','.safetensors','.jinja')) or f['Path']=='LICENSE')]
assert any(f['Path'].endswith('.safetensors') for f in files)
def valid(p,f):
 if not p.exists() or p.stat().st_size!=f['Size']:return False
 h=hashlib.sha256()
 with p.open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()==f['Sha256']
def fetch(f):
 assert '/' not in f['Path'];p=dest/f['Path']
 if not valid(p,f):
  partial=p.with_suffix(p.suffix+'.partial')
  url=base+'repo?'+urllib.parse.urlencode({'Revision':f['Revision'],'FilePath':f['Path']})
  subprocess.run(['curl','--fail','-L','--retry','2','--max-time','900','-sS',url,'-o',str(partial)],check=True)
  assert valid(partial,f),f['Path'];partial.replace(p)
 print(json.dumps({'file':f['Path'],'sha256_verified':True}),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fetch,files))
(dest/'verified.json').write_text(json.dumps({'repository':'Qwen/Qwen2.5-VL-7B-Instruct','files':files},indent=2))
print('MODEL_VERIFIED',str(dest),flush=True)
