"""Run all five authorized comparisons, retain successful stages on resume."""
import os,sys,subprocess,time,traceback
from .campaign7_common import ROOT,RUN,read,status,initialize

def wait_for(path,job):
    while not path.exists():
        try:os.kill(read(RUN/'jobs.json')[job],0)
        except ProcessLookupError:raise RuntimeError(job+' stopped before completion')
        time.sleep(5)

def stage(name):
    print('START',name,flush=True)
    with (RUN/(name+'-warnings.log')).open('a') as err:subprocess.run([sys.executable,'-u','-m','src.'+name],cwd=ROOT,stderr=err,check=True)
    print('COMPLETE',name,flush=True)

def main():
    initialize()
    try:
        wait_for(RUN/'warmup/selection_lock.json','warmup_pid')
        assert read(RUN/'video_preflight.json')['passed'] and read(RUN/'mouth_preflight.json')['passed']
        stage('campaign7_mouth');stage('campaign7_video')
        wait_for(RUN/'baseline/complete.json','baseline_pid')
        for name in ('campaign7_fusion','campaign7_stress','campaign7_release','campaign7_evaluate','campaign7_report'):stage(name)
        status('complete',all_five_experiments_complete=True,calibration_repaired=True)
    except Exception as error:status('failed',error=repr(error),traceback=traceback.format_exc());raise

if __name__=='__main__':main()
