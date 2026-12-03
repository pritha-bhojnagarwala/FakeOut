"""Freeze development-only choices, verify stored/live parity, then safely release."""
from pathlib import Path
import subprocess,time,urllib.request
import numpy as np
import torch
from .campaign7_common import ROOT,RUN,BASE,manifest,read,key,status
from .campaign7_video import KINDS
from .campaign7_predict import Predictor,decode
from .campaign7_fusion import predict,FEATURES
from .campaign7_clips import cooked
from .campaign7_mouth import encode_sequences
from .experiment5_dense import read_images
from .full_ffpp import digest,write_json
from .robust_common import lock_config


def verify_parameters():
    # Native spatial checkpoints store model_state; use the public loader for its schema.
    from .spatial import load_checkpoint
    source=load_checkpoint(RUN/'warmup/best.pt',torch.device('cpu'))[0].state_dict();report={}
    for kind in KINDS:
        current=torch.load(RUN/'video'/kind/'best.pt',map_location='cpu',weights_only=True)['state'];changed=[]
        for name,before in source.items():
            after=current['image.'+name]
            if torch.equal(before,after):continue
            assert kind!='frozen' and name.startswith('encoder.layer4.1.') and not name.endswith(('running_mean','running_var','num_batches_tracked')), (kind,name)
            changed.append(name)
        if kind!='frozen':assert changed,kind
        report[kind]={'changed_image_parameters':changed,'prefix_and_bn_unchanged':True}
    report['pretrained_mouth']=read(RUN/'mouth/pretrained_tcn/selection_lock.json')['earlier_blocks_and_bn_statistics_unchanged'];return report


def parity():
    videos=[]
    for label in (0,1):
        videos.append(next(v for v in manifest()['videos'] if v['partition']=='calibration' and v['label']==label and read(RUN/'clips'/(key(v['video_id'])+'.json'))['windows']))
    gpu=Predictor('mps');checks=[];batch_inputs=[];batch_expected=[];old={v['video_id']:v for v in read(ROOT/'runs/improve_v4/manifest.json')['videos']}
    expected={k:{r['video_id']:r['score'] for r in read(RUN/'video'/k/'development_scores.json')} for k in KINDS}
    expected.update({'mouth_'+k:{r['video_id']:r['score'] for r in read(RUN/'mouth'/k/'development_scores.json')} for k in ('pooled','tcn','pretrained_tcn')})
    expected['legacy_joint']={r['video_id']:r['score'] for r in read(RUN/'legacy_joint_scores.json')}
    for v in videos:
        pixels,raw=read_images(old[v['video_id']]);raw['images']=[(p,None) for p in pixels];arrays,meta=cooked(raw);stored=read(RUN/'clips'/(key(v['video_id'])+'.json'));assert meta['windows']==stored['windows']
        with np.load(RUN/'clips'/(key(v['video_id'])+'.npz'),allow_pickle=False) as a:
            for name,value in arrays.items():np.testing.assert_array_equal(a[name],value)
        values=gpu.video_scores(arrays,meta)
        with np.load(RUN/'mouth/features'/(key(v['video_id'])+'.npz'),allow_pickle=False) as a:features=a['features'].astype('float32')
        values.update(gpu.mouth_scores(features))
        from .experiment5_features import encode_images
        from .campaign6_temporal import score
        f,*_=encode_images(gpu.legacy_encoder,None,pixels,gpu.device);r=score(gpu.legacy,[{'video':{},'arrays':{'dense_features':f},'windows':raw['windows']}],gpu.device);values['legacy_joint']=r[0]['score'] if r else None
        for name,value in values.items():
            target=expected[name].get(v['video_id']);assert (target is None)==(value is None),(v['video_id'],name)
            if target is not None:np.testing.assert_allclose(value,target,atol=.002,rtol=.002,err_msg=name)
        # Recompute the source decode independently; verify the cache is the exact runtime crop path.
        live=decode(v['video_path'],mouth=True);assert live['meta']['windows']==meta['windows']
        for name,value in arrays.items():np.testing.assert_array_equal(live['arrays'][name],value)
        actual=gpu.analyze(decoded=live)['extra_scores']
        for name,target in values.items():
            assert (target is None)==(actual.get(name) is None),name
            if target is not None:np.testing.assert_allclose(actual[name],target,atol=.003,rtol=.003,err_msg=name)
        batch_inputs.append(live);batch_expected.append(actual)
        checks.append({'video_id':v['video_id'],'cache_runtime_scores_match':True,'source_decode_exact_pixels':True,'values':values})
    for result,expected in zip(gpu.analyze_many(batch_inputs),batch_expected,strict=True):
        for name,target in expected.items():
            value=result['extra_scores'].get(name);assert (target is None)==(value is None),name
            if target is not None:np.testing.assert_allclose(value,target,atol=.003,rtol=.003,err_msg=name)
    # CPU and MPS compare the same actual calibrated clips, including new mouth heads.
    cpu=Predictor('cpu');v=videos[-1];p=RUN/'clips'/(key(v['video_id'])+'.npz');meta=read(p.with_suffix('.json'))
    with np.load(p,allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
    a=gpu.video_scores(arrays,meta);b=cpu.video_scores(arrays,meta)
    with np.load(RUN/'mouth/features'/(key(v['video_id'])+'.npz'),allow_pickle=False) as f:features=f['features'].astype('float32')
    a.update(gpu.mouth_scores(features));b.update(cpu.mouth_scores(features))
    for k in a:
        if a[k] is not None:np.testing.assert_allclose(a[k],b[k],atol=.003,rtol=.003,err_msg=k)
    return {'passed':True,'cases':checks,'cpu_mps_parity':True,'batched_single_video_parity':True,'fresh_mouth_source_vs_cached_features':True,'all_new_variants_compared_to_exported_development_scores':True}


def verify_cli():
    from .campaign7_baseline import infer
    row=next(v for v in manifest()['videos'] if v['partition']=='calibration' and v['domain']=='Celeb-DF' and v['label']==0)
    reference=infer(row);baseline=read(ROOT/reference['result_path']);assert baseline['fusion']['status']=='complete'
    from .campaign7_predict import SevenPredictor
    from copy import deepcopy
    pipeline=SevenPredictor(RUN/'model.json','cpu');actual=deepcopy(baseline);pipeline.apply(row['video_path'],actual)
    development=next(r for r in read(RUN/'fusion/development_scores.json') if r['video_id']==row['video_id'])
    expected=float(predict(read(RUN/'fusion/weights.json'),[development])[0]);np.testing.assert_allclose(actual['fusion']['score'],expected,atol=.004,rtol=.004)
    assert actual['fusion']['model_id']=='experiments_v7';assert actual['branches']==baseline['branches']
    write_json(RUN/'attachment_verification.json',{'passed':True,'video_id':row['video_id'],'expected':expected,'actual':actual['fusion']['score'],'old_branch_cards_preserved':True,'actual_baseline_runtime_used':True})


def deploy(eligible):
    if not eligible:return {'deployed':False,'reason':'Development promotion checks did not all pass; retained live v5.'}
    server=ROOT/'app/server.py';launcher=ROOT/'mac/demo.sh';old_server=server.read_text();old_launcher=launcher.read_text();backup=RUN/'deployment_backup';backup.mkdir(exist_ok=True)
    (backup/'server.py').write_text(old_server);(backup/'demo.sh').write_text(old_launcher)
    marker="'five_experiments_pipeline_v5':'src.predict_experiments5'"
    assert marker in old_server
    try:
        updated=old_server if "'incremental_video_pipeline_v7':" in old_server else old_server.replace(marker,marker+",'incremental_video_pipeline_v7':'src.campaign7_predict'")
        updated=updated.replace("('anchored_v1','experiments_v5')","('anchored_v1','experiments_v5','experiments_v7')")
        compile(updated,str(server),'exec')
        namespace={'__name__':'app.server_v7_preflight','__package__':'app','__file__':str(server)};exec(compile(updated,str(server),'exec'),namespace)
        from copy import deepcopy
        branch={'score':.2,'adapted_score':.8,'status':'complete'}
        old={'fusion':{'model_id':'experiments_v5'},'branches':{'spatial':deepcopy(branch)}};new={'fusion':{'model_id':'experiments_v7'},'branches':{'spatial':deepcopy(branch)}}
        assert namespace['branch_display_scores'](old)['branches']==namespace['branch_display_scores'](new)['branches']
        server.write_text(updated);launcher.write_text(old_launcher.replace('runs/experiments_v5/model.json','runs/experiments_v7/model.json'))
        subprocess.run(['launchctl','kickstart','-k','gui/501/local.fakeout.demo'],check=True,capture_output=True)
        healthy=False
        for _ in range(30):
            try:
                with urllib.request.urlopen('http://127.0.0.1:8765/api/health',timeout=3) as response:
                    data=__import__('json').loads(response.read());healthy=data.get('model_id')=='experiments_v7'
                if healthy:break
            except Exception:pass
            time.sleep(1)
        assert healthy,'New server failed health check'
        return {'deployed':True,'model_id':'experiments_v7','health':data,'decision_before_diagnostic_test_replays':True}
    except Exception:
        server.write_text(old_server);launcher.write_text(old_launcher);subprocess.run(['launchctl','kickstart','-k','gui/501/local.fakeout.demo'],check=True,capture_output=True);raise


def main():
    if (RUN/'release_complete.json').exists():return
    assert read(RUN/'batch_preflight.json')['passed'] and digest(ROOT/'src/campaign7_predict.py')==read(RUN/'batch_preflight.json')['source_sha256'];assert read(RUN/'mouth_extraction_parity.json')['passed'];assert digest(ROOT/'src/campaign7_mouth_extract.py')==read(RUN/'mouth_extraction_parity.json')['source_sha256'];torch.set_num_threads(2);report=verify_parameters();write_json(RUN/'parameter_verification.json',report);verified=parity();write_json(RUN/'runtime_verification.json',verified)
    subprocess.run([str(ROOT/'.venv-mac/bin/python'),'-m','unittest','tests.test_campaign7','-q'],cwd=ROOT,check=True)
    bindings=[BASE,RUN/'fusion/weights.json',RUN/'fusion/candidate.json',RUN/'fusion/selection_lock.json',RUN/'warmup/best.pt',RUN/'manifest.json',RUN/'split_lock.json',RUN/'video/resource_lock.json']
    bindings.extend(RUN/'video'/k/'best.pt' for k in KINDS);bindings.extend(RUN/'mouth'/k/'best.pt' for k in ('pooled','tcn','pretrained_tcn'))
    from .motion import LANDMARKER
    bindings.extend([Path(LANDMARKER),ROOT/'models/face_detection_yunet_2026may.onnx',ROOT/'runs/experiments_v6/spatial/selection.json',ROOT/'models/lipreading/resnet18_mstcn_video.pth',ROOT/'runs/experiments_v6/temporal/joint_contrastive/best.pt',ROOT/read(ROOT/'runs/experiments_v6/spatial/selection.json')['path']])
    sources=list((ROOT/'src').glob('campaign7_*.py'))+[ROOT/'src'/n for n in ('experiment5_dense.py','experiment5_features.py','campaign6_temporal.py','spatial.py','spatial_data.py','mouth_speech.py','robust_motion_extract.py','robust_tracking.py','video_utils.py','face_tracking.py','motion.py')]
    sources.extend((ROOT/'third_party/lipreading/lipreading').rglob('*.py'))
    eligible=read(RUN/'fusion/report.json')['candidate_eligible'];model={'format':'incremental_video_pipeline_v7','model_id':'experiments_v7','baseline':str(BASE.relative_to(ROOT)),
        'weights':'runs/experiments_v7/fusion/weights.json','threshold':read(RUN/'fusion/weights.json')['threshold'],'eligible_for_deployment':eligible,
        'bindings_sha256':{str(p.relative_to(ROOT)):digest(p) for p in bindings},'sources_sha256':{str(p.relative_to(ROOT)):digest(p) for p in sources},
        'legacy_exposure_disclosed':True,'choices_frozen_before_audit_and_test':True,'environment':{'torch':str(torch.__version__),'numpy':str(np.__version__)}}
    lock_config(RUN/'model.json',model);verify_cli();write_json(RUN/'deployment.json',deploy(eligible));write_json(RUN/'release_complete.json',{'model_sha256':digest(RUN/'model.json'),'passed':True,'deployed':eligible});status('release_verified',deployed=eligible)

if __name__=='__main__':main()
