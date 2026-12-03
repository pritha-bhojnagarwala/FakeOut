"""Finish the final selected release and all existing-data diagnostic reports."""
import json
import subprocess
import sys
import time
import traceback
from .full_ffpp import write_json
from .improvement_policy import ROOT,RUN as PARENT

RUN=PARENT/'anchored/release'


def stage(name):
    print('Starting anchored release stage',name,flush=True)
    with (RUN/(name.rsplit('.',1)[-1]+'-warnings.log')).open('a') as err:
        subprocess.run([sys.executable,'-u','-m',name],cwd=ROOT,stderr=err,check=True)


def main():
    try:
        assert json.loads((RUN/'runtime_verification.json').read_text())['passed']
        stage('src.deploy_anchored_release');stage('src.evaluate_anchored_release')
        while True:
            p=PARENT/'retention/status.json'
            if p.exists() and json.loads(p.read_text()).get('stage') in ('complete','failed'):break
            time.sleep(10)
        deployment=json.loads((RUN/'deployment.json').read_text());write_json(RUN/'status.json',{'stage':'complete','deployment':deployment})
        write_json(PARENT/'status.json',{'stage':'complete','active_model':'anchored_v1' if deployment['deployed'] else 'retention_v1',
            'deployment':deployment,'final_results':str(RUN/'results.txt'),'no_new_datasets':True})
        print('COMPLETE final anchored branch/fusion campaign',flush=True)
    except Exception as error:
        write_json(RUN/'status.json',{'stage':'failed','error':repr(error),'traceback':traceback.format_exc()});raise


if __name__=='__main__':main()
