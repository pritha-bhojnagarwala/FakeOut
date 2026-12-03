"""Run final retaining-model deployment and diagnostic comparisons persistently."""
import json
import subprocess
import sys
import time
import traceback
from .full_ffpp import write_json
from .improvement_policy import ROOT,RUN as PARENT

RUN=PARENT/'retention'


def stage(module):
    print('Starting retention stage',module,flush=True)
    with (RUN/(module.rsplit('.',1)[-1]+'-warnings.log')).open('a') as err:
        subprocess.run([sys.executable,'-u','-m',module],cwd=ROOT,stderr=err,check=True)


def main():
    try:
        while not (RUN/'runtime_verification.json').exists():time.sleep(5)
        stage('src.deploy_retention');stage('src.evaluate_retention')
        while True:
            p=PARENT/'status.json'
            if p.exists() and json.loads(p.read_text()).get('stage') in ('complete','failed'):break
            time.sleep(10)
        deployment=json.loads((RUN/'deployment.json').read_text())
        write_json(RUN/'status.json',{'stage':'complete','deployment':deployment})
        write_json(PARENT/'status.json',{'stage':'complete','active_model':'retention_v1' if deployment['deployed'] else 'fusion_v1',
            'deployment':deployment,'parent_candidate_rejected':True,'retention_results':str(RUN/'results.txt')})
        print('COMPLETE branch improvements and retained-expert fusion campaign',flush=True)
    except Exception as error:
        write_json(RUN/'status.json',{'stage':'failed','error':repr(error),'traceback':traceback.format_exc()});raise


if __name__=='__main__':main()
