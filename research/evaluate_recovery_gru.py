"""Frozen GRU comparisons on previously examined source-separated test sets."""
import json
from pathlib import Path
import numpy as np
import torch
from .full_ffpp import digest,write_json
from .extract_motion_upgrade import digest_text
from .robust_common import lock_config
from .recovery_common import ROOT,RUN,TRANSFER,ENCODER,replay_sets
from .recovery_features import raw_images,encode
from .spatial import load_checkpoint
from .train_temporal import TemporalModel
from .transfer_common import metrics
from .report_transfer import paired_interval


def files():
    paths=[RUN/'protocol.json',RUN/'feature_config.json',RUN/'temporal/selection_lock.json',ENCODER]
    for s in ('one_hz','four_hz_bursts'):
        paths.extend(RUN/'temporal'/s/p for p in ('best.pt','report.json','test_selection_lock.json','test_selection_lock.sha256'))
    paths.extend(Path(__file__).with_name(n) for n in ('evaluate_recovery_gru.py','recovery_features.py','recovery_common.py','train_temporal.py','video_utils.py','face_tracking.py','spatial.py'))
    paths.extend([ROOT/'runs/temporal_gru_v1/test_report.json',ROOT/'runs/temporal_gru_v1/test_selection_lock.json',
        TRANSFER/'temporal/report.json',TRANSFER/'final/report.json',TRANSFER/'external/report.json'])
    return {str(p):digest(p) for p in paths}


def score(model,features,windows):
    if not windows:return None
    indices=torch.tensor([w+[w[-1]]*(8-len(w)) for w in windows]);lengths=torch.tensor([len(w) for w in windows])
    with torch.inference_mode():return float(model(torch.from_numpy(features)[indices],lengths).sigmoid().mean())


def baselines(split):
    old_threshold=json.loads((ROOT/'runs/temporal_gru_v1/test_selection_lock.json').read_text())['threshold']
    cal=json.loads((TRANSFER/'temporal/report.json').read_text())['baseline_recalibrated_threshold']
    if split=='ffpp_replay':
        r=json.loads((ROOT/'runs/temporal_gru_v1/test_report.json').read_text());rows=r['test_videos']
        return {'original':(rows,old_threshold),'original_recalibrated':(rows,cal)}
    r=json.loads((TRANSFER/('final' if split=='celeb_replay' else 'external')/'report.json').read_text())['scores']
    return {name:(r[key]['temporal']['scores'],r[key]['temporal']['metrics']['overall']['threshold'])
        for name,key in [('original','baseline_original'),('original_recalibrated','baseline_recalibrated'),('transfer_v1','candidate')]}


def main():
    out=RUN/'evaluation';out.mkdir(exist_ok=True);cache=out/'features';cache.mkdir(exist_ok=True)
    reports={s:json.loads((RUN/'temporal'/s/'report.json').read_text()) for s in ('one_hz','four_hz_bursts')}
    lock={'files_sha256':files(),'thresholds':{s:r['threshold'] for s,r in reports.items()},
        'selected_schedule':json.loads((RUN/'temporal/selection_lock.json').read_text())['selected_schedule'],
        'rule':'All choices frozen before replay; previously examined datasets give diagnostic comparisons, not new independent confirmation.'}
    torch.set_num_threads(2);device=torch.device('mps');assert torch.backends.mps.is_available()
    encoder,_=load_checkpoint(ENCODER,device);models={}
    encoder_sha=digest(ENCODER);extractor_sha=digest(Path(__file__).with_name('recovery_features.py'))
    for s in reports:
        directory=RUN/'temporal'/s;l=json.loads((directory/'test_selection_lock.json').read_text())
        assert l['spatial_checkpoint_sha256']==digest(ENCODER) and l['checkpoint_sha256']==digest(directory/'best.pt')
        model=TemporalModel().eval();model.load_state_dict(torch.load(directory/'best.pt',map_location='cpu',weights_only=True)['model_state_dict']);models[s]=model
    verification=RUN/'runtime_verification.json'
    if not verification.exists():
        manifest=json.loads((TRANSFER/'manifest.json').read_text());checks=[]
        for label in (0,1):
            v=sorted([v for v in manifest['videos'] if v['split']=='val' and v['label']==label],key=lambda v:v['video_id'])[0]
            r=json.loads((RUN/'features'/(digest_text(v['video_id'])+'.json')).read_text())
            with np.load(r['arrays_path'],allow_pickle=False) as arrays:reference=arrays['features']
            images,_,windows,_=raw_images(v['video_path']);features=encode(encoder,images,device)
            for schedule,model in models.items():
                a=score(model,reference,r['windows'][schedule]);b=score(model,features,windows[schedule])
                assert (a is None)==(b is None)
                if a is not None:np.testing.assert_allclose(a,b,atol=1e-4,rtol=1e-4)
                checks.append({'video_id':v['video_id'],'schedule':schedule,'passed':True})
        write_json(verification,{'validation_only':True,'checks':checks,'tolerance':1e-4})
    lock['runtime_verification_sha256']=digest(verification)
    lock_config(out/'selection_lock.json',lock)
    for split,videos in replay_sets().items():
        target=out/split;target.mkdir(exist_ok=True);records=target/'records';records.mkdir(exist_ok=True)
        if (target/'report.json').exists():continue
        complete=[]
        for number,v in enumerate(videos,1):
            record_path=records/(v['video_sha256']+'.json')
            if record_path.exists():
                record=json.loads(record_path.read_text());assert record['video']==v
            else:
                array_path=cache/(v['video_sha256']+'.npz');meta_path=array_path.with_suffix('.json')
                if meta_path.exists():
                    meta=json.loads(meta_path.read_text());assert meta['encoder_sha256']==encoder_sha and meta['extractor_sha256']==extractor_sha
                    assert digest(array_path)==meta['arrays_sha256']
                    with np.load(array_path,allow_pickle=False) as arrays:features=arrays['features']
                    windows=meta['windows']
                else:
                    assert digest(v['video_path'])==v['video_sha256']
                    images,frames,windows,info=raw_images(v['video_path']);features=encode(encoder,images,device)
                    temp=array_path.with_suffix('.tmp.npz');np.savez_compressed(temp,features=features);temp.replace(array_path)
                    meta={'encoder_sha256':encoder_sha,'extractor_sha256':extractor_sha,
                        'arrays_sha256':digest(array_path),'frames':frames,'windows':windows,'sampling':info}
                    write_json(meta_path,meta)
                record={'video':v,'scores':{s:score(model,features,windows[s]) for s,model in models.items()},
                    'window_counts':{s:len(windows[s]) for s in models}}
                write_json(record_path,record)
            complete.append(record)
            if number%25==0 or number==len(videos):
                write_json(target/'status.json',{'state':'evaluating','completed':number,'expected':len(videos)})
                print('Recovery GRU diagnostic replay',split,number,'/',len(videos),flush=True)
        assert files()==lock['files_sha256']
        results={}
        for s in models:
            rows=[{**r['video'],'score':r['scores'][s]} for r in complete if r['scores'][s] is not None]
            results[s]={'metrics':metrics(rows,lock['thresholds'][s]),'covered':len(rows),'expected':len(videos),'scores':rows}
        reference=baselines(split);comparisons={}
        for s in models:
            comparisons[s]={}
            for name,(old,threshold) in reference.items():
                by_old={r['video_id']:r for r in old};by_new={r['video_id']:r for r in results[s]['scores']};ids=sorted(by_old.keys()&by_new.keys())
                a=[by_old[i] for i in ids];b=[by_new[i] for i in ids]
                comparisons[s][name]={'common_coverage':len(ids),'baseline':metrics(a,threshold)['overall'],
                    'candidate':metrics(b,lock['thresholds'][s])['overall'],
                    'uncertainty':paired_interval(a,b,threshold,lock['thresholds'][s])}
        baseline_metrics={name:{'metrics':metrics(rows,threshold),'covered':len(rows),'expected':len(videos)} for name,(rows,threshold) in reference.items()}
        write_json(target/'report.json',{'split':split,'scores':results,'baselines':baseline_metrics,'paired_comparisons':comparisons,
            'selection_lock_sha256':digest(out/'selection_lock.json'),'independent_new_test':False,'limitations':[lock['rule'],
            'Source-group bootstrap is not identity-clustered. Burst sampling examines only three short regions of each video.']})
        write_json(target/'status.json',{'state':'complete','completed':len(videos),'expected':len(videos),'failures':[]})
    print('COMPLETE encoder-compatible GRU comparisons.',flush=True)


if __name__=='__main__':main()
