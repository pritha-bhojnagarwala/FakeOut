"""Immutable live-model reference, including the newly reserved calibration inputs."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess,sys
from pathlib import Path
from .campaign7_common import ROOT,RUN,BASE,manifest,read,key,status
from .full_ffpp import digest,write_json
from .anchored_fusion import predict
from .robust_common import lock_config

def infer(v):
    out=RUN/'baseline/runtime'/v['video_sha256'];out.mkdir(parents=True,exist_ok=True);result=out/'result.json'
    if result.exists():data=read(result)
    else:
        assert digest(v['video_path'])==v['video_sha256']
        command=[sys.executable,'-u','-m','src.predict_experiments5','--improvement-model',str(BASE),'--video',v['video_path'],
            '--checkpoint','runs/spatial_full_local_fresh_v1/selected.pt','--temporal-run','runs/temporal_gru_v1',
            '--frequency-report','runs/frequency_fft_v1/report.json','--motion-model','runs/motion_upgrade_hybrid_v1/model.json',
            '--lip-audio-model','runs/lip_audio_heads_v1/model.json','--output',str(result),'--device','cpu','--threads','1']
        with (out/'inference.log').open('w') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
        data=read(result)
    assert data.get('fusion',{}).get('model_id')=='experiments_v5' or data.get('fusion',{}).get('status')!='complete'
    score=data.get('fusion',{}).get('score') if data.get('fusion',{}).get('status')=='complete' else None
    return {**v,'score':score,'origin':'actual retained runtime','result_path':str(result.relative_to(ROOT))}

def main():
    out=RUN/'baseline';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    lock_config(out/'config.json',{'baseline_sha256':digest(BASE),'source_sha256':digest(__file__),'manifest_sha256':digest(RUN/'manifest.json'),'cutoff_unchanged':True})
    legacy={r['video_id']:r for r in read(ROOT/'runs/improve_v4/selection/development_scores.json')};weights=read(ROOT/'runs/improve_v4/anchored/release/weights.json')
    videos=[v for v in manifest()['videos'] if v['partition'] in ('branch_selection','fusion_fit','calibration')];values=[];pending=[]
    records=out/'records';records.mkdir(exist_ok=True)
    for v in videos:
        p=records/(key(v['video_id'])+'.json')
        if p.exists():r=read(p);assert r['video_sha256']==v['video_sha256'];values.append(r);continue
        if v['video_id'] in legacy:
            old=legacy[v['video_id']];probability,count,*_=predict(weights,[old]);score=float(probability[0]) if count[0]>=2 else None
            r={**v,'score':score,'origin':'verified frozen development branch scores'};write_json(p,r);values.append(r)
        else:pending.append(v)
    completed=0
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(infer,v):v for v in pending}
        for future in as_completed(futures):
            r=future.result();write_json(records/(key(r['video_id'])+'.json'),r);values.append(r);completed+=1
            if completed%5==0:write_json(RUN/'baseline_status.json',{'completed':completed,'expected':len(pending)});print('Baseline new calibration',completed,'/',len(pending),flush=True)
    assert len(values)==len(videos);write_json(out/'development_scores.json',values);write_json(out/'complete.json',{'videos':len(values),'new_runtime_inputs':len(pending),'baseline_cutoff':weights['threshold']})

if __name__=='__main__':main()
