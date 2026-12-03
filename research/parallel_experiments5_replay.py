"""Share frozen replay work by traversing the same cohorts from the opposite end."""
import json,os,time,traceback
from pathlib import Path
from .experiment5_common import ROOT,RUN
from .full_ffpp import digest
from .robust_common import lock_config


def atomic(path,value):
    path=Path(path);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def main():
    if (RUN/'evaluation/complete.json').exists():return
    import src.evaluate_experiments5 as evaluator
    import src.report_experiments5 as reporter
    out=RUN/'evaluation_parallel';out.mkdir(exist_ok=True)
    config={'model_sha256':digest(RUN/'model.json'),'evaluator_sha256':digest(ROOT/'src/evaluate_experiments5.py'),
        'helper_sha256':digest(__file__),'method':'Reverse full-cohort traversal with the identical frozen evaluator; skip existing canonical records. A few frontier computations may overlap.',
        'writes':'Unique per-process temporary JSON files, then atomic replace. Every cohort report still requires its full cohort.',
        'fitting_or_selection':False,'helper_progress':'Private status only; primary runner owns final summary.'}
    lock_config(out/'protocol.json',config)
    original_sets=evaluator.replay_sets
    evaluator.replay_sets=lambda:{key:list(reversed(values)) for key,values in original_sets().items()}
    evaluator.write_json=atomic
    def status(stage,**details):
        atomic(out/'status.json',{'stage':stage,**details});print(stage,details,flush=True)
    evaluator.status=status
    # Only the primary coordinator publishes the final cross-cohort summary.
    reporter.main=lambda:None
    try:
        evaluator.main();atomic(out/'complete.json',{'state':'complete','no_models_or_thresholds_changed':True})
    except Exception as error:
        atomic(out/'status.json',{'stage':'failed','error':repr(error),'traceback':traceback.format_exc()});raise


if __name__=='__main__':main()
