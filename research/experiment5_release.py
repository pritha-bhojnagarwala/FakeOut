"""Freeze all five experiment decisions, verify actual runtime and deploy safely."""
import json,os,subprocess,sys,time
from pathlib import Path
from urllib.request import Request,urlopen
from .experiment5_common import ROOT,RUN,BASE,initialize,status
from .full_ffpp import digest,write_json

SOURCES=['experiment5_common.py','experiment5_dense.py','experiment5_features.py','experiment5_temporal.py',
    'experiment5_fusion.py','experiment5_uncertainty.py','predict_experiments5.py']


def freeze():
    if (RUN/'selection_lock.json').exists():return json.loads((RUN/'model.json').read_text())
    initialize();fusion=json.loads((RUN/'fusion/report.json').read_text());policy=json.loads((RUN/'uncertainty/policy.json').read_text());weights=json.loads((RUN/'fusion/weights.json').read_text())
    dependencies=[BASE,RUN/'fusion/weights.json',RUN/'uncertainty/policy.json',RUN/'encoders/selection.json',RUN/'branch_selection.json',
        RUN/'temporal/dense/best.pt',RUN/'temporal/sparse/best.pt',ROOT/'runs/improve_v4/branches/spectrum_cnn/best.pt']
    d=json.loads((RUN/'encoders/selection.json').read_text());dependencies.append(ROOT/d['path'])
    eligible=fusion['candidate_eligible'] or policy['uncertainty_enabled']
    cfg={'format':'five_experiments_pipeline_v5','model_id':'experiments_v5','baseline':str(BASE.relative_to(ROOT)),
        'weights':str((RUN/'fusion/weights.json').relative_to(ROOT)),'policy':str((RUN/'uncertainty/policy.json').relative_to(ROOT)),
        'threshold':weights['threshold'],'eligible_for_deployment':bool(eligible),
        'bindings_sha256':{str(p.relative_to(ROOT)):digest(p) for p in dependencies},
        'sources_sha256':{'src/'+name:digest(ROOT/'src'/name) for name in SOURCES}}
    write_json(RUN/'model.json',cfg);write_json(RUN/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),
        'fusion_sha256':digest(RUN/'fusion/selection_lock.json'),'uncertainty_sha256':digest(RUN/'uncertainty/selection_lock.json'),
        'protocol_sha256':digest(RUN/'protocol.json'),'dense_split_audit_sha256':digest(RUN/'dense_split_audit.json'),
        'audit_source_sha256':digest(ROOT/'src/experiment5_audit.py'),'test_used':False})
    return cfg


def verify():
    cfg=freeze()
    if (RUN/'runtime_verification.json').exists():return
    m=initialize();videos=[v for v in m['videos'] if v['partition']=='calibration'];chosen=[next(v for v in videos if v['label']==label and v['domain']=='FF++') for label in (0,1)]
    lookup={r['video_id']:r for r in json.loads((RUN/'frozen_validation_scores.json').read_text())};results=[]
    from .predict_experiments5 import FivePredictor
    from .experiment5_fusion import predict
    import numpy as np,torch
    torch.set_num_threads(1);pipeline=FivePredictor(RUN/'model.json')
    baseline_only=pipeline.model.get('baseline_only',False)
    if pipeline.extra is None:pipeline.load_evidence()
    probe_extra=pipeline.extra;probe_sparse=pipeline.sparse_model
    candidate=json.loads((RUN/'fusion/candidate.json').read_text())
    for v in chosen:
        folder=RUN/'runtime'/v['video_sha256'];folder.mkdir(parents=True,exist_ok=True);out=folder/'result.json'
        command=[sys.executable,'-u','-m','src.predict_spatial','--video',v['video_path'],'--checkpoint','runs/spatial_full_local_fresh_v1/selected.pt',
            '--temporal-run','runs/temporal_gru_v1','--frequency-report','runs/frequency_fft_v1/report.json','--motion-model','runs/motion_upgrade_hybrid_v1/model.json',
            '--lip-audio-model','runs/lip_audio_heads_v1/model.json','--output',str(out),'--device','cpu','--threads','1']
        if v['label']==0:command.extend(['--recheck','--recheck-index','2'])
        with (folder/'inference.log').open('w') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
        data=json.loads(out.read_text());pipeline.inner.attach(v['video_path'],data)
        base=float(data['fusion']['score']);expected=lookup[v['video_id']]
        np.testing.assert_allclose(base,expected['baseline'],atol=3e-4,rtol=3e-4)
        pipeline.extra=probe_extra;pipeline.sparse_model=probe_sparse
        row=pipeline.row(v['video_path'],data)
        for key in ('new_scores','local','times'):np.testing.assert_allclose(np.asarray(row[key],dtype=float),np.asarray(expected[key],dtype=float),atol=3e-4,rtol=3e-4,equal_nan=True)
        actual=float(predict(pipeline.model,[row])[0]);np.testing.assert_allclose(actual,expected['score'],atol=3e-4,rtol=3e-4)
        np.testing.assert_allclose(predict(candidate,[row]),predict(candidate,[expected]),atol=3e-4,rtol=3e-4)
        if baseline_only:pipeline.extra=None
        shifted=data.get('recheck',{}).get('result')
        pipeline.apply(v['video_path'],data,allow_recheck=shifted is None)
        if shifted is not None:
            pipeline.apply(v['video_path'],shifted,allow_recheck=False)
            assert shifted['sampling']['start_offset_seconds']>0 and shifted['fusion']['model_id']=='experiments_v5'
            if pipeline.extra is not None and data['video_metadata']['duration']>5 and data['dense_review_windows'] and shifted['dense_review_windows']:
                assert data['dense_review_windows']!=shifted['dense_review_windows']
        out.write_text(json.dumps(data,allow_nan=False));results.append({'video_id':v['video_id'],'fusion':data['fusion'],'manual_recheck_verified':shifted is not None})
    write_json(RUN/'runtime_verification.json',{'passed':True,'model_sha256':digest(RUN/'model.json'),'examples':results,'candidate_evidence_verified_even_if_not_deployed':True,'absolute_tolerance':.0003})
    status('runtime_verified')


def deploy():
    cfg=freeze();verify()
    if not cfg['eligible_for_deployment']:
        write_json(RUN/'deployment.json',{'deployed':False,'reason':'All experiments completed, but no candidate met held validation deployment checks.'});return
    from .deploy_retention import busy
    while busy():time.sleep(5)
    launcher=ROOT/'mac/demo.sh';old=launcher.read_text();backup=RUN/'demo_before.sh'
    if not backup.exists():backup.write_text(old)
    previous='--improvement-model runs/improve_v4/anchored/release/model.json';current='--improvement-model runs/experiments_v5/model.json'
    assert previous in old or current in old
    launcher.write_text(old.replace(previous,current));service=f'gui/{os.getuid()}/local.fakeout.demo'
    try:
        subprocess.run(['launchctl','kickstart','-k',service],check=True)
        for i in range(40):
            try:
                health=json.load(urlopen('http://127.0.0.1:8765/api/health',timeout=3))
                if health.get('model_id')=='experiments_v5':break
            except Exception:pass
            time.sleep(1)
        else:raise RuntimeError('New website model did not start')
        v=next(v for v in initialize()['videos'] if v['partition']=='calibration' and v['label']==0 and v['domain']=='FF++')
        job=json.load(urlopen(Request('http://127.0.0.1:8765/api/analyze?filename=verification.mp4',data=Path(v['video_path']).read_bytes(),method='POST'),timeout=60))
        for i in range(550):
            response=json.load(urlopen('http://127.0.0.1:8765/api/jobs/'+job['id'],timeout=10))
            if response['status']=='failed':raise RuntimeError('Website smoke analysis failed')
            if response['status']=='complete':
                assert response['result']['fusion']['model_id']=='experiments_v5';break
            time.sleep(2)
        else:raise TimeoutError('Website smoke analysis timed out')
        write_json(RUN/'deployment.json',{'deployed':True,'health':health,'verified_job':job['id'],'fusion':response['result']['fusion'],'selection':'Held development only, before any test replay.'})
    except Exception:
        launcher.write_text(old);subprocess.run(['launchctl','kickstart','-k',service],check=True);raise


def main():freeze();verify();deploy()


if __name__=='__main__':main()
