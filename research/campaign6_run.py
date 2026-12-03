"""Resumable native campaign; each stage owns its checkpoint and completion lock."""
import subprocess,sys,traceback
from .campaign6_common import ROOT,RUN,initialize,status,read
from .full_ffpp import write_json

STAGES=('campaign6_spatial','campaign6_features','campaign6_heads','campaign6_temporal',
        'campaign6_fusion','campaign6_stress','campaign6_release','campaign6_evaluate','campaign6_report')

def main():
    initialize();assert (RUN/'identity_complete.json').exists();assert read(RUN/'preflight.json')['passed']
    try:
        for name in STAGES:
            print('START STAGE',name,flush=True)
            with (RUN/(name+'-warnings.log')).open('a') as err:
                subprocess.run([sys.executable,'-u','-m','src.'+name],cwd=ROOT,stderr=err,check=True)
            print('COMPLETE STAGE',name,flush=True)
        status('complete',all_seven_experiments_complete=True)
    except Exception as error:
        status('failed',error=repr(error),traceback=traceback.format_exc());raise

if __name__=='__main__':main()
