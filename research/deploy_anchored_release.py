"""Apply the stricter validation-approved anchored release, with rollback."""
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.request import Request,urlopen
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN as PARENT
from .evaluate_anchored_release import seal
from .deploy_retention import busy

RUN=PARENT/'anchored/release'


def main():
    config=seal()
    if not config['eligible_for_deployment']:
        write_json(RUN/'deployment.json',{'deployed':False,'reason':'Strict source-held validation checks failed.'});return
    while busy():time.sleep(10)
    launcher=ROOT/'mac/demo.sh';original=launcher.read_text();backup=RUN/'demo_before.sh'
    if not backup.exists():backup.write_text(original)
    expected='--improvement-model runs/improve_v4/retention/model.json'
    assert expected in original or '--improvement-model runs/improve_v4/anchored/release/model.json' in original
    launcher.write_text(original.replace(expected,'--improvement-model runs/improve_v4/anchored/release/model.json'))
    service=f'gui/{os.getuid()}/local.fakeout.demo'
    try:
        subprocess.run(['launchctl','kickstart','-k',service],check=True)
        for _ in range(30):
            try:
                health=json.load(urlopen('http://127.0.0.1:8765/api/health',timeout=3))
                if health.get('model_id')=='anchored_v1':break
            except Exception:pass
            time.sleep(1)
        else:raise RuntimeError('Anchored release did not start')
        videos=json.loads((PARENT/'manifest.json').read_text())['videos'];v=next(v for v in videos if v['video_id']=='youtube:000:c23')
        job=json.load(urlopen(Request('http://127.0.0.1:8765/api/analyze?filename=verification.mp4',data=Path(v['video_path']).read_bytes(),method='POST'),timeout=60))
        deadline=time.monotonic()+1100
        while time.monotonic()<deadline:
            result=json.load(urlopen('http://127.0.0.1:8765/api/jobs/'+job['id'],timeout=10))
            if result['status']=='failed':raise RuntimeError('Anchored live analysis failed')
            if result['status']=='complete':assert result['result']['fusion']['model_id']=='anchored_v1';break
            time.sleep(2)
        else:raise TimeoutError('Anchored live analysis timed out')
        write_json(RUN/'deployment.json',{'deployed':True,'health':health,'model_sha256':digest(RUN/'model.json'),'verified_job':job['id'],
            'fusion':result['result']['fusion'],'selection_basis':'Joint held-development and source-crossfit checks only.'})
        print('DEPLOYED strict validation-approved anchored release',flush=True)
    except Exception:
        launcher.write_text(original);subprocess.run(['launchctl','kickstart','-k',service],check=True);raise


if __name__=='__main__':main()
