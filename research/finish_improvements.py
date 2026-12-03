"""Persistent authorized improvement campaign: train, verify, replay and deploy."""
import json
import subprocess
import sys
import time
import traceback
from .full_ffpp import write_json
from .improvement_policy import ROOT,RUN,initialize,status


def stage(name):
    print('Starting improvement stage',name,flush=True)
    with (RUN/(name.rsplit('.',1)[-1]+'-warnings.log')).open('a') as err:
        subprocess.run([sys.executable,'-u','-m',name],cwd=ROOT,stderr=err,check=True)


def main():
    initialize()
    try:
        while not (RUN/'features/complete.json').exists():
            warning=RUN/'feature-warnings.log'
            if warning.exists() and 'Traceback' in warning.read_text():raise RuntimeError('Shared feature preparation failed')
            time.sleep(10)
        if not (RUN/'motion/complete.json').exists():stage('src.improvement_motion')
        for module in ('src.train_improvement_branches','src.select_improvement_branches','src.train_improvement_fusion',
                       'src.verify_improvement_runtime','src.report_improvements','src.evaluate_improvements',
                       'src.report_improvements','src.deploy_improvements'):
            stage(module)
        status('complete',deployment=json.loads((RUN/'deployment.json').read_text()),new_datasets_used=False)
        print('COMPLETE branch and fusion improvement campaign',flush=True)
    except Exception as error:
        status('failed',error=repr(error),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
