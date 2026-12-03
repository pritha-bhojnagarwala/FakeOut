"""Freeze choices before audit/test use and verify saved-array/runtime parity."""
import json,os,subprocess,time
from pathlib import Path
from urllib.request import Request,urlopen
import cv2
import numpy as np
from PIL import Image
import torch
from .campaign6_common import ROOT,RUN,manifest,read,status,limited
from .campaign6_features import load_records
from .campaign6_predict import Predictor
from .campaign6_temporal import score as temporal_score
from .campaign6_heads import neural_scores,logistic_scores
from .experiment5_dense import read_images
from .full_ffpp import digest,write_json

SOURCES=['campaign6_common.py','campaign6_features.py','campaign6_heads.py','campaign6_temporal.py',
         'campaign6_spatial.py','campaign6_fusion.py','campaign6_predict.py','campaign6_clip_adapt.py',
         'spatial.py','spatial_data.py','experiment5_dense.py','experiment5_features.py',
         'improvement_observations.py','improvement_features.py','video_utils.py','face_tracking.py']

def freeze():
    if (RUN/'selection_lock.json').exists():return read(RUN/'model.json')
    configs=[(RUN/'features/config.json','campaign6_features.py'),(RUN/'fusion/protocol.json','campaign6_fusion.py')]
    configs += [(RUN/'spatial'/kind/'config.json','campaign6_spatial.py') for kind in ('natural','self_blend')]
    configs += [(RUN/'heads'/kind/'config.json','campaign6_heads.py') for kind in ('adapter','residual')]
    configs += [(RUN/'heads/projection/config.json','campaign6_clip_adapt.py')]
    configs += [(RUN/'temporal'/kind/'config.json','campaign6_temporal.py') for kind in ('appearance','delta_only','joint_contrastive')]
    for path,module in configs:assert read(path)['source_sha256']==digest(ROOT/'src'/module),'Training source changed: '+str(path)
    assert read(RUN/'crop_split_audit.json')['passed']
    # Freeze a fair operating-budget reference without changing the live model.
    from .transfer_common import cutoff
    from .campaign6_common import coverage_metrics
    baseline_cal=[{**r,'score':r['baseline']} for r in read(RUN/'fusion/development_scores.json') if r['partition']=='calibration' and r['baseline'] is not None]
    matched_cut,domains=cutoff(baseline_cal,.05)
    write_json(RUN/'fusion/matched_fpr_baseline.json',{'threshold':matched_cut,'calibration_domain_cutoffs':domains,
        'calibration':coverage_metrics(baseline_cal,baseline_cal,matched_cut),'rule':'Diagnostic baseline cutoff fitted on genuine calibration scores only, before any audit/test replay. Same 5% validation budget, not a guarantee of equal test FPR. Live baseline cutoff unchanged.'})
    d=read(RUN/'spatial/selection.json');t=read(RUN/'temporal/selection.json')['kind'];c=read(RUN/'heads/clip_selection.json')['kind']
    dependencies=[ROOT/'runs/experiments_v5/model.json',RUN/'fusion/weights.json',RUN/'fusion/frozen_variants.json',RUN/'fusion/matched_fpr_baseline.json',RUN/'spatial/selection.json',ROOT/d['path'],
        RUN/'heads/clip_selection.json',RUN/'temporal/selection.json',RUN/'temporal'/t/'best.pt',RUN/'heads/residual/best.pt',
        RUN/'heads/linear/model.json' if c=='linear' else RUN/'heads'/c/'best.pt',RUN/'assets/open_clip_model.safetensors']
    report=read(RUN/'fusion/report.json');cfg={'format':'seven_experiments_pipeline_v6','model_id':'experiments_v6','threshold':read(RUN/'fusion/weights.json')['threshold'],
        'eligible_for_deployment':report['eligible_for_deployment'],'bindings_sha256':{str(p.relative_to(ROOT)):digest(p) for p in dependencies},
        'sources_sha256':{'src/'+name:digest(ROOT/'src'/name) for name in SOURCES}}
    write_json(RUN/'model.json',cfg);write_json(RUN/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),'protocol_sha256':digest(RUN/'protocol.json'),
        'manifest_sha256':digest(RUN/'manifest.json'),'fusion_sha256':digest(RUN/'fusion/selection_lock.json'),'audit_or_test_used_for_selection':False})
    return cfg

def verify():
    cfg=freeze()
    if (RUN/'runtime_verification.json').exists():return
    torch.set_num_threads(2)
    initial=torch.load(RUN/'assets/imagenet_resnet18.pth',map_location='cpu',weights_only=True);audits={}
    for kind in ('natural','self_blend'):
        trained=torch.load(RUN/'spatial'/kind/'best.pt',map_location='cpu',weights_only=True)['model_state_dict'];changed=[]
        for name,value in initial.items():
            if name.startswith('fc.'):continue
            updated=not torch.equal(value,trained['encoder.'+name])
            if updated:changed.append(name)
            if not name.startswith('layer4.') or name.endswith(('running_mean','running_var','num_batches_tracked')):assert not updated,(kind,name)
        assert changed and all(name.startswith('layer4.') for name in changed)
        audits[kind]={'changed_encoder_keys':changed,'prefix_and_all_batchnorm_statistics_unchanged':True,'fresh_imagenet_initialization':True}
    write_json(RUN/'encoder_weight_audit.json',{'passed':True,'candidates':audits})
    records=load_records();chosen=[next(r for r in records if r['video']['partition']=='calibration' and r['video']['domain']=='FF++' and r['video']['label']==label) for label in (0,1)]
    predictor=Predictor('cpu');m=manifest();samples={}
    for s in m['samples']:samples.setdefault(s['video_id'],[]).append(s)
    results=[]
    for r in chosen:
        v=r['video'];pixels=[]
        for s in sorted(samples[v['video_id']],key=lambda s:s['timestamp_seconds_estimated']):
            with Image.open(s['crop_path']) as im:pixels.append(np.asarray(im.convert('RGB')).copy())
        legacy={k:val for k,val in v.items() if k not in ('legacy_partition','identity_component','identity_screened')};legacy['partition']=v['legacy_partition'];images,dense=read_images(legacy);dense['images']=[(im,None) for im in images]
        fresh,evidence=predictor.evidence(pixels,dense)
        batched=predictor.analyze_many([{'decoded':(dense,{'pixels':pixels}),'legacy':[None,None]}])[0]
        np.testing.assert_allclose(np.asarray(batched['branch_scores'][:4],dtype=float),np.asarray(fresh,dtype=float),atol=.0004,rtol=.0004,equal_nan=True)
        expected=[]
        for path in [RUN/'spatial'/predictor.spatial['kind']/'development_scores.json',RUN/'heads'/predictor.clip_kind/'development_scores.json',RUN/'temporal'/predictor.temporal_kind/'development_scores.json',RUN/'heads/residual/development_scores.json']:
            lookup={x['video_id']:x['score'] for x in read(path)};expected.append(lookup.get(v['video_id']))
        np.testing.assert_allclose(np.asarray(fresh,dtype=float),np.asarray(expected,dtype=float),atol=4e-4,rtol=4e-4,equal_nan=True)
        # Also decode the original video: detection must agree with prepared crops.
        actual=predictor.analyze(v['video_path'])
        np.testing.assert_allclose(np.asarray(actual['branch_scores'][:4],dtype=float),np.asarray(expected,dtype=float),atol=.002,rtol=.002,equal_nan=True)
        results.append({'video_id':v['video_id'],'cached_expected':expected,'cpu_actual':fresh,'source_decode_actual':actual['branch_scores'][:4],'evidence':evidence})
    write_json(RUN/'runtime_verification.json',{'passed':True,'model_sha256':digest(RUN/'model.json'),'examples':results,'source_decode_tolerance':.002,'cached_tolerance':.0004})

def deploy():
    cfg=freeze();verify()
    if not cfg['eligible_for_deployment']:
        write_json(RUN/'deployment.json',{'deployed':False,'retained_model':'experiments_v5','reason':'Candidate failed frozen development safeguards; absent calibration domains also block promotion.'});return
    # This branch is reached only with complete calibration evidence and runtime parity.
    from .deploy_retention import busy
    while busy():time.sleep(5)
    server=ROOT/'app/server.py';source=server.read_text();old="'five_experiments_pipeline_v5':'src.predict_experiments5'"
    new=old+",'seven_experiments_pipeline_v6':'src.campaign6_predict'"
    assert old in source;launcher=ROOT/'mac/demo.sh';launch=launcher.read_text();assert '--improvement-model runs/experiments_v5/model.json' in launch
    (RUN/'server_before.py').write_text(source);(RUN/'demo_before.sh').write_text(launch)
    server.write_text(source.replace(old,new));launcher.write_text(launch.replace('--improvement-model runs/experiments_v5/model.json','--improvement-model runs/experiments_v6/model.json'))
    service=f'gui/{os.getuid()}/local.fakeout.demo'
    try:
        subprocess.run(['launchctl','kickstart','-k',service],check=True)
        for _ in range(45):
            try:
                health=json.load(urlopen('http://127.0.0.1:8765/api/health',timeout=3))
                if health.get('model_id')=='experiments_v6':break
            except Exception:pass
            time.sleep(1)
        else:raise RuntimeError('Candidate service did not become ready')
        v=next(v for v in manifest()['videos'] if v['partition']=='calibration' and v['domain']=='FF++' and v['label']==0)
        job=json.load(urlopen(Request('http://127.0.0.1:8765/api/analyze?filename=verification.mp4',data=Path(v['video_path']).read_bytes(),method='POST'),timeout=60))
        for _ in range(300):
            result=json.load(urlopen('http://127.0.0.1:8765/api/jobs/'+job['id'],timeout=10))
            if result['status']=='failed':raise RuntimeError('Candidate website analysis failed')
            if result['status']=='complete':assert result['result']['fusion']['model_id']=='experiments_v6';break
            time.sleep(2)
        else:raise TimeoutError('Candidate website analysis timed out')
        write_json(RUN/'deployment.json',{'deployed':True,'health':health,'verified_job':job['id']})
    except Exception:
        server.write_text(source);launcher.write_text(launch);subprocess.run(['launchctl','kickstart','-k',service],check=True);raise

def main():freeze();verify();deploy();status('choices_frozen_and_runtime_verified')
if __name__=='__main__':main()
