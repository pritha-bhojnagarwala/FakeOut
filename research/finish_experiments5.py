"""Run all five authorized experiments to completion, independently of Terminal."""
import json,os,subprocess,sys,time,traceback
from .experiment5_common import ROOT,RUN,initialize,status
from .full_ffpp import write_json


def stage(module):
    status('starting_'+module)
    with (RUN/(module.split('.')[-1]+'-warnings.log')).open('a') as err:
        subprocess.run([sys.executable,'-u','-m',module],cwd=ROOT,stderr=err,check=True)


def wait_for(path,job):
    while not path.exists():
        pid=json.loads((RUN/'jobs.json').read_text())[job]
        try:os.kill(pid,0)
        except ProcessLookupError:raise RuntimeError('Preparation worker ended before completion: '+job)
        time.sleep(10)


def main():
    initialize()
    try:
        wait_for(RUN/'encoders/selection.json','encoder_pid');stage('src.experiment5_stress')
        for name in ('src.experiment5_features','src.experiment5_temporal','src.experiment5_fusion','src.experiment5_uncertainty',
                     'src.experiment5_release','src.evaluate_experiments5'):
            stage(name)
        status('complete',deployment=json.loads((RUN/'deployment.json').read_text()),all_five_experiments_complete=True)
    except Exception as error:
        status('failed',error=repr(error),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
