"""Resource-only FF++ replay parallel to DFD, using the frozen evaluator unchanged.

Private outputs are atomically published only as a complete split. The main
runner can therefore skip a completed replay without sharing in-progress files.
"""
import os,fcntl,shutil,traceback
from pathlib import Path
from .campaign7_common import ROOT,RUN,read
from .full_ffpp import digest,write_json
from . import campaign7_evaluate as evaluator

class MainRunnerReachedSplit(Exception):pass


def main():
    split='ffpp_replay';target=RUN/'evaluation'/split;outcome=RUN/'parallel_ffpp_outcome.json';scratch=RUN/'parallel_ffpp';progress=RUN/'parallel_ffpp_status.json'
    with (RUN/'parallel_ffpp.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (target/'report.json').exists():write_json(outcome,{'published':False,'reason':'Main runner already completed FF++'});return
        if target.exists():write_json(outcome,{'published':False,'reason':'Main runner already entered FF++'});return
        scratch.mkdir(exist_ok=True);evaluation=scratch/'evaluation';evaluation.mkdir(exist_ok=True)
        links={'model.json':RUN/'model.json','runtime_verification.json':RUN/'runtime_verification.json','fusion':RUN/'fusion',
            'evaluation/identity_audit':RUN/'evaluation/identity_audit','evaluation/selection_lock.json':RUN/'evaluation/selection_lock.json'}
        for name,original in links.items():
            p=scratch/name
            if not p.exists():p.symlink_to(original,target_is_directory=original.is_dir())
        source_sets=evaluator.replay_sets
        evaluator.RUN=scratch;evaluator.replay_sets=lambda:{split:source_sets()[split]}
        def status(stage,**kw):
            current=read(RUN/'status.json')
            if current.get('split')==split and target.exists():raise MainRunnerReachedSplit()
            write_json(progress,{'stage':stage,**kw});print(stage,kw,flush=True)
        evaluator.status=status
        try:
            evaluator.main();source=evaluation/split;report=read(source/'report.json');assert report['baseline']['expected']==2000
            resources={'resource_scheduling_only':True,'dataset':split,'decode_workers':4,'parallel_with_dfd':True,
                'model_sha256':digest(RUN/'model.json'),'frozen_evaluator_sha256':digest(ROOT/'src/campaign7_evaluate.py'),
                'scheduler_sha256':digest(__file__),'samples_models_thresholds_unchanged':True}
            write_json(source/'execution_resources.json',resources);published=False
            if not target.exists():
                try:source.rename(target);published=True
                except OSError:
                    if not target.exists():raise
            write_json(outcome,{**resources,'published':published,'reason':'Completed split published atomically' if published else 'Main runner already entered split'})
            write_json(progress,{'stage':'complete','published':published})
        except MainRunnerReachedSplit:
            write_json(outcome,{'published':False,'reason':'Stopped duplicate work after main runner entered FF++'});write_json(progress,{'stage':'skipped'})
        except Exception as error:
            write_json(progress,{'stage':'failed','error':repr(error),'traceback':traceback.format_exc()});raise
        finally:
            for name in links:
                p=scratch/name
                if p.is_symlink():p.unlink()
            # Includes only this scheduler's unpublished derived results, never inputs.
            shutil.rmtree(scratch)

if __name__=='__main__':main()
