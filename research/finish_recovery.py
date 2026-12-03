"""Run the authorized GRU experiment and comparisons independently of Terminal."""
import json
import os
import subprocess
import sys
import time
import traceback
from .full_ffpp import write_json
from .recovery_common import ROOT,RUN,initialize


def stage(module):
    print('Starting recovery stage',module,flush=True)
    with (RUN/(module.rsplit('.',1)[-1]+'-warnings.log')).open('a') as err:
        subprocess.run([sys.executable,'-u','-m',module],cwd=ROOT,stderr=err,check=True)


def main():
    initialize();os.chdir(ROOT)
    try:
        write_json(RUN/'pipeline_status.json',{'state':'encoding_matched_encoder_features'})
        stage('src.prepare_recovery_features')
        write_json(RUN/'pipeline_status.json',{'state':'training_gru_candidates'})
        stage('src.train_recovery_gru')
        stage('src.report_recovery')
        write_json(RUN/'pipeline_status.json',{'state':'diagnostic_replays'})
        stage('src.evaluate_recovery_gru')
        while not (RUN/'motion_fallback/completion.json').exists():
            if (RUN/'motion-fallback-warnings.log').exists() and 'Traceback' in (RUN/'motion-fallback-warnings.log').read_text():raise RuntimeError('Motion fallback stage failed; inspect its warning log')
            time.sleep(15)
        stage('src.report_recovery')
        write_json(RUN/'pipeline_status.json',{'state':'complete','new_datasets_used':False,'website_models_changed':False,'fusion_trained':False})
        print('COMPLETE motion fallback and new GRU experiment.',flush=True)
    except Exception as e:
        write_json(RUN/'pipeline_status.json',{'state':'failed','error':repr(e),'traceback':traceback.format_exc()});raise


if __name__=='__main__':main()
