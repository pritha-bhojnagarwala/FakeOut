"""Watch the authorized v2 download and finish all frozen evaluation reports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from .full_ffpp import write_json


def main():
    root=Path(__file__).resolve().parents[1];os.chdir(root)
    directory=Path('runs/branch_evaluation_progress');directory.mkdir(exist_ok=True)
    runs=['final_remaining_branches_v1','celeb_df_v1_frozen_v1','celeb_df_v2_frozen_v1']
    child=None;last=None;candidate=None;observed=None;completed=set()
    while True:
        state={}
        for run in runs:
            path=Path('runs')/run/'status.json'
            state[run]=json.loads(path.read_text()) if path.exists() else {'state':'waiting'}
            report=Path('runs')/run/'report.json'
            ablation=Path('runs/motion_removal_frozen_v1')/(run+'_report.json')
            if report.exists() and not ablation.exists():
                subprocess.run([sys.executable,'-u','-m','src.motion_ablation_evaluation','--evaluate',str(report.parent)],check=True)
            if report.exists() and ablation.exists():completed.add(run)
        if child is not None and child.poll() is not None:
            if child.returncode:raise RuntimeError('Celeb-DF v2 evaluation failed; inspect its warning log and resume')
            child=None
        if not (Path('runs/celeb_df_v2_frozen_v1/report.json').exists()) and child is None:
            found=None
            for path in root.glob('*.zip'):
                try:
                    with zipfile.ZipFile(path) as z:
                        count=sum(n.endswith('.mp4') and '/Celeb-synthesis/' in '/'+n for n in z.namelist())
                    if count==5639:found=(str(path),path.stat().st_size,path.stat().st_mtime_ns);break
                except (OSError,zipfile.BadZipFile):continue
            if found and found==observed:
                candidate=Path(found[0])
            observed=found
            # Use one external predictor at a time while FF++ extraction runs.
            if candidate and (Path('runs/celeb_df_v1_frozen_v1/report.json').exists()):
                target=Path('runs/celeb_df_v2_frozen_v1');target.mkdir(exist_ok=True)
                env={**os.environ,'MPLCONFIGDIR':str((root/'runs/demo_service/matplotlib').resolve())}
                with (target/'progress.log').open('a') as out,(target/'warnings.log').open('a') as err:
                    evaluator='src.evaluate_celeb_df_parallel' if (target/'manifest.json').exists() else 'src.evaluate_celeb_df'
                    child=subprocess.Popen([sys.executable,'-u','-m',evaluator,'--archive',str(candidate)],
                        stdout=out,stderr=err,env=env,start_new_session=True)
                print('STARTED Celeb-DF v2 official 518-video frozen evaluation:',candidate.name,flush=True)
        state['v2_archive']=candidate.name if candidate else 'Waiting for a complete v2 zip; v1 is already running'
        state['completed_with_motion_ablations']=sorted(completed)
        if state!=last:
            print(json.dumps(state),flush=True);last=state
        write_json(directory/'status.json',state)
        if len(completed)==3:
            print('COMPLETE: FF++ final tests, Celeb-DF v1 and v2, and all frozen motion removal comparisons.',flush=True)
            break
        time.sleep(30)


if __name__=='__main__':main()
