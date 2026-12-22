import concurrent.futures,hashlib,json,os,pathlib,subprocess,time,urllib.parse
root=pathlib.Path('/home/hjh/interactive-ai-comm')
for key,relative in {'TMPDIR':'tmp','XDG_CACHE_HOME':'cache','HF_HOME':'hf','PYTHONPYCACHEPREFIX':'cache/pycache'}.items():
 os.environ[key]=str(root/relative);(root/relative).mkdir(parents=True,exist_ok=True)
dest=root/'models/Qwen2.5-VL-3B-Instruct';dest.mkdir(parents=True,exist_ok=True)
assert subprocess.check_output(['findmnt','-T',str(dest),'-n','-o','FSTYPE'],text=True).strip()=='ceph'
stat=os.statvfs(dest);assert stat.f_bavail*stat.f_frsize>20*1024**3
files=json.loads((root/'tmp/modelscope-files.json').read_text())['Data']['Files']
files=[f for f in files if f['Type']=='blob' and (f['Path'].endswith(('.json','.txt','.safetensors','.jinja')) or f['Path']=='LICENSE')]
def fetch(f):
 name=f['Path'];assert '/' not in name
 p=dest/name
 def good():
  if not p.exists() or p.stat().st_size!=f['Size']:return False
  h=hashlib.sha256()
  with p.open('rb') as stream:
   for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
  return h.hexdigest()==f['Sha256']
 if not good():
  url='https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-VL-3B-Instruct/repo?'+urllib.parse.urlencode({'Revision':f['Revision'],'FilePath':name})
  subprocess.run(['curl','-L','--fail','--retry','2','--max-time','900','--silent','--show-error',url,'-o',str(p)],check=True)
  assert good(), 'hash mismatch: '+name
 print(json.dumps({'file':name,'bytes':f['Size'],'sha256_verified':True}),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(fetch,files))
(root/'model_manifest.json').write_text(json.dumps(files,indent=2))
print('FILES_READY',flush=True)
for _ in range(120):
 log=root/'logs/install.log'
 if (root/'environment_ready').exists() or (log.exists() and 'Successfully installed' in log.read_text()):
  subprocess.run([str(root/'venv/bin/python'),'-c','from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor; import torch; print(torch.__version__,flush=True)'],check=True)
  (root/'model_path.txt').write_text(str(dest)+'\n');print('MODEL_AND_ENV_READY',flush=True);break
 time.sleep(10)
else:raise RuntimeError('Dependency preparation not ready')
