"""Bounded production entry point; outputs are exclusively under --output."""
import argparse,json,subprocess,sys,time,traceback
from pathlib import Path
from pilot import write_json
from selector.data import make_splits
from selector.train import train

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--model-path',required=True);p.add_argument('--device',default='cuda',choices=['cpu','cuda']);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);start=time.time();status={'status':'running','started_unix':start,'smoke':a.smoke};write_json(a.output/'status.json',status)
    try:
        manifest=make_splits(a.output/'data',sizes=(8,4,4,2) if a.smoke else (2000,200,200,6))
        train(a.output/'data',a.output/'training',a.device,epochs=2 if a.smoke else 20,seeds=(11,) if a.smoke else (11,22,33))
        if not a.smoke:
            subprocess.run([sys.executable,'-m','selector.evaluate','--data',str(a.output/'data'),'--training',str(a.output/'training'),'--output',str(a.output/'receiver'),'--model-path',a.model_path],check=True,timeout=1900)
        status.update(status='completed',finished_unix=time.time(),elapsed_seconds=time.time()-start)
    except Exception:
        status.update(status='failed',error=traceback.format_exc(),finished_unix=time.time());raise
    finally:write_json(a.output/'status.json',status)
if __name__=='__main__':main()
