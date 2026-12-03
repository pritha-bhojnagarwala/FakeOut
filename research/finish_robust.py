"""Complete authorized steps 1–4 locally, then run frozen diagnostic replays."""
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from .full_ffpp import write_json
from .robust_common import ROOT,RUN


def run(module):
    print('Starting stage',module,flush=True)
    with (RUN/(module.rsplit('.',1)[-1]+'-warnings.log')).open('a') as err:
        subprocess.run([sys.executable,'-u','-m',module],cwd=ROOT,stderr=err,check=True)


def wait(path,completed=False,warning=None):
    while True:
        if warning and warning.exists() and 'Traceback' in warning.read_text():raise RuntimeError('Stage failed; inspect '+str(warning))
        if path.exists():
            value=json.loads(path.read_text())
            if value.get('state')=='failed':raise RuntimeError('Preparation failed: '+str(value.get('failures',[])[:3]))
            if not completed or value.get('state')=='complete':return
        time.sleep(30)


def main():
    os.chdir(ROOT)
    try:
        write_json(RUN/'pipeline_status.json',{'state':'waiting_for_preparation_and_spatial','scope':'steps_1_through_4'})
        wait(RUN/'spatial/selection_lock.json',warning=RUN/'spatial-warnings.log')
        wait(RUN/'feature_status.json',completed=True,warning=RUN/'preparation-warnings.log')
        write_json(RUN/'pipeline_status.json',{'state':'mouth_embedding'})
        run('src.encode_robust_mouth')
        with (RUN/'frequency-warnings.log').open('a') as err:
            frequency=subprocess.Popen([sys.executable,'-u','-m','src.train_robust_frequency'],cwd=ROOT,stderr=err,start_new_session=True)
        try:
            write_json(RUN/'pipeline_status.json',{'state':'fitting_motion_and_frequency'})
            run('src.train_robust_motion')
            if frequency.wait():raise RuntimeError('Frequency fitting failed')
        finally:
            if frequency.poll() is None:os.killpg(frequency.pid,signal.SIGTERM)
        run('src.report_robust')
        write_json(RUN/'pipeline_status.json',{'state':'diagnostic_replays','independent_new_test':False})
        run('src.evaluate_robust')
        run('src.report_robust')
        write_json(RUN/'pipeline_status.json',{'state':'complete','steps':[1,2,3,4],'fusion_trained':False,
            'demo_replaced':False,'independent_new_dataset_validation':'not yet available'})
        print('COMPLETE steps 1–4. Reports saved; demo and fusion unchanged.',flush=True)
    except Exception as e:
        write_json(RUN/'pipeline_status.json',{'state':'failed','error':repr(e),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__':main()
