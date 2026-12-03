"""Deploy the validation-approved retaining model and verify a real upload."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from urllib.request import Request,urlopen
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN as PARENT
from .evaluate_retention import seal

RUN=PARENT/'retention'


def busy():
    for line in subprocess.check_output(['ps','-axo','command='],text=True).splitlines():
        try:tokens=shlex.split(line)
        except ValueError:continue
        if any(tokens[i]=='-m' and tokens[i+1] in ('src.predict_spatial','src.predict_improved','src.predict_retention','src.predict_anchored') for i in range(len(tokens)-1)):return True
    return False


def main():
    config=seal()
    if not config['eligible_for_deployment']:
        write_json(RUN/'deployment.json',{'deployed':False,'reason':'Validation retention checks failed; existing website retained.'});return
    while busy():time.sleep(10)
    launcher=ROOT/'mac/demo.sh';backup=RUN/'demo_before.sh'
    if not backup.exists():backup.write_text(launcher.read_text())
    original=backup.read_text();lines=original.rstrip()
    if '--improvement-model' in lines:raise RuntimeError('Unexpected earlier pipeline launcher; preserve and inspect before changing')
    launcher.write_text(chr(10).join([lines+' '+chr(92),'  --improvement-model runs/improve_v4/retention/model.json','']))
    service=f'gui/{os.getuid()}/local.fakeout.demo'
    try:
        subprocess.run(['launchctl','kickstart','-k',service],check=True)
        for _ in range(30):
            try:
                health=json.load(urlopen('http://127.0.0.1:8765/api/health',timeout=3))
                if health.get('model_id')=='retention_v1':break
            except Exception:pass
            time.sleep(1)
        else:raise RuntimeError('Retention website did not start')
        videos=json.loads((PARENT/'manifest.json').read_text())['videos'];v=next(v for v in videos if v['partition']=='branch_selection' and v['domain']=='FF++' and v['label']==0 and v.get('selected_primary_crops',0)>=3)
        job=json.load(urlopen(Request('http://127.0.0.1:8765/api/analyze?filename=verification.mp4',data=Path(v['video_path']).read_bytes(),method='POST'),timeout=60))
        deadline=time.monotonic()+1100
        while time.monotonic()<deadline:
            result=json.load(urlopen('http://127.0.0.1:8765/api/jobs/'+job['id'],timeout=10))
            if result['status']=='failed':raise RuntimeError('Retention website analysis failed')
            if result['status']=='complete':
                assert result['result']['fusion']['model_id']=='retention_v1';break
            time.sleep(2)
        else:raise TimeoutError('Retention website analysis timed out')
        write_json(RUN/'deployment.json',{'deployed':True,'model_sha256':digest(RUN/'model.json'),'health':health,'verified_job':job['id'],
            'validation_only_smoke_test':True,'fusion':result['result']['fusion'],'selection_basis':'Pre-test validation only; existing test replay does not choose deployment.'})
        print('DEPLOYED original-plus-improved retained fusion with verified live upload',flush=True)
    except Exception:
        launcher.write_text(original);subprocess.run(['launchctl','kickstart','-k',service],check=True);raise


if __name__=='__main__':main()
