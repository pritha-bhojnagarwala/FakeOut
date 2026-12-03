"""Deploy only the pre-test validation decision after runtime verification."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from urllib.request import Request,urlopen
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN,status


def busy():
    for line in subprocess.check_output(['ps','-axo','command='],text=True).splitlines():
        try:tokens=shlex.split(line)
        except ValueError:continue
        if any(tokens[i:i+2] in (['-m','src.predict_spatial'],['-m','src.predict_improved']) for i in range(len(tokens)-1)):return True
    return False


def main():
    config=json.loads((RUN/'model.json').read_text());verification=json.loads((RUN/'runtime_verification.json').read_text())
    assert verification['passed'] and verification['model_sha256']==digest(RUN/'model.json')
    if not config['eligible_for_deployment']:
        write_json(RUN/'deployment.json',{'deployed':False,'reason':'New fusion did not pass predeclared validation checks; existing website retained.'});return
    status('waiting_for_idle_website')
    while busy():time.sleep(10)
    launcher=ROOT/'mac/demo.sh';original=launcher.read_text();backup=RUN/'demo_before.sh'
    if not backup.exists():backup.write_text(original)
    if '--improvement-model' not in original:
        launcher.write_text(chr(10).join([original.rstrip()+' '+chr(92),'  --improvement-model runs/improve_v4/model.json','']))
    subprocess.run(['launchctl','kickstart','-k',f'gui/{os.getuid()}/local.fakeout.demo'],check=True)
    health=None
    for _ in range(30):
        try:
            health=json.load(urlopen('http://127.0.0.1:8765/api/health',timeout=3))
            if health.get('model_id')=='improve_v4':break
        except Exception:pass
        time.sleep(1)
    if not health or health.get('model_id')!='improve_v4':
        launcher.write_text(backup.read_text());subprocess.run(['launchctl','kickstart','-k',f'gui/{os.getuid()}/local.fakeout.demo'],check=True)
        raise RuntimeError('Improved website startup failed; previous launcher restored')
    try:
        manifest=json.loads((RUN/'manifest.json').read_text())
        example=next(v for v in manifest['videos'] if v['partition']=='branch_selection' and v['domain']=='FF++' and v['label']==0 and v.get('selected_primary_crops',0)>=3)
        uploaded=json.load(urlopen(Request('http://127.0.0.1:8765/api/analyze?filename=verification.mp4',
            data=Path(example['video_path']).read_bytes(),method='POST'),timeout=60))
        deadline=time.monotonic()+1100
        while time.monotonic()<deadline:
            job=json.load(urlopen('http://127.0.0.1:8765/api/jobs/'+uploaded['id'],timeout=10))
            if job['status']=='failed':raise RuntimeError('Live improved inference failed')
            if job['status']=='complete':
                assert job['result']['fusion']['model_id']=='improve_v4'
                write_json(RUN/'website_verification.json',{'passed':True,'validation_only':True,'job_id':uploaded['id'],
                    'fusion':job['result']['fusion'],'video_id':example['video_id']});break
            time.sleep(2)
        else:raise TimeoutError('Live improved inference did not finish')
    except Exception:
        launcher.write_text(backup.read_text());subprocess.run(['launchctl','kickstart','-k',f'gui/{os.getuid()}/local.fakeout.demo'],check=True)
        raise RuntimeError('Live improved analysis check failed; previous website restored')
    write_json(RUN/'deployment.json',{'deployed':True,'model_sha256':digest(RUN/'model.json'),'health':health,
        'selection_basis':'Pre-test validation checks only; no model choice from test scores.'})
    print('DEPLOYED validated improved pipeline',flush=True)


if __name__=='__main__':main()
