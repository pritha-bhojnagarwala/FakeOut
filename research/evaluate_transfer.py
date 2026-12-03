"""Freeze all validation choices, verify inference, then open the fresh holdout."""
import json
from pathlib import Path,PurePosixPath
import zipfile
import numpy as np
import torch

from .full_ffpp import digest,write_json
from .predict_transfer_pair import PairPredictor
from .predict_spatial import predict_video
from .transfer_common import metrics

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/transfer_v1';OUT=RUN/'final'
BRANCHES=('spatial','temporal','frequency','motion')


def model_files():
    paths=[RUN/'protocol.json',RUN/'manifest.json']
    for branch,names in {'spatial':['selected.pt','report.json','selection_lock.json'],
        'temporal':['best.pt','report.json','test_selection_lock.json','test_selection_lock.sha256'],
        'frequency':['model.json','classifier.joblib','report.json'],
        'motion':['model.json','aggregate.joblib','base/model.json','base/classifiers.joblib','mouth/model.json','mouth/classifier.joblib','report.json']}.items():
        paths += [RUN/branch/name for name in names]
    paths += [ROOT/'runs/spatial_full_local_fresh_v1/selected.pt',ROOT/'runs/temporal_gru_v1/best.pt',
        ROOT/'runs/temporal_gru_v1/test_selection_lock.json',ROOT/'runs/frequency_fft_v1/report.json',
        ROOT/'runs/motion_upgrade_hybrid_v1/model.json',ROOT/'runs/motion_upgrade_hybrid_v1/aggregate.joblib',
        ROOT/'runs/motion_upgrade_dense_heads_v1/model.json',ROOT/'runs/motion_upgrade_dense_heads_v1/classifiers.joblib',
        ROOT/'runs/motion_mouth_speech_head_v1/model.json',ROOT/'runs/motion_mouth_speech_head_v1/classifier.joblib']
    paths += [Path(__file__).with_name(n) for n in ('evaluate_transfer.py','predict_transfer_pair.py','transfer_common.py',
        'motion_shared.py','motion.py','motion_measurements.py','face_tracking.py','video_utils.py','mouth_speech.py',
        'motion_learning.py','mouth_motion_predict.py','train_mouth_motion.py','train_frequency_fft.py')]
    return {str(p):digest(p) for p in paths}


def validation_gate(reports):
    gates={}
    for branch,r in reports.items():
        candidate=r['candidate']['by_domain'];baseline=r['baseline_recalibrated']['by_domain'];original=r['baseline_original_cutoff']['by_domain']
        required=[candidate.get('Celeb-DF',{}).get('balanced_accuracy'),baseline.get('Celeb-DF',{}).get('balanced_accuracy'),
            candidate.get('FF++',{}).get('balanced_accuracy'),baseline.get('FF++',{}).get('balanced_accuracy'),
            original.get('FF++',{}).get('balanced_accuracy'),candidate.get('Celeb-DF',{}).get('roc_auc'),baseline.get('Celeb-DF',{}).get('roc_auc')]
        if any(v is None for v in required):
            gates[branch]={'eligible':False,'checks':{'sufficient_validation_classes':False}};continue
        checks={'cdf_balanced_accuracy_gain_at_least_3pp':candidate['Celeb-DF']['balanced_accuracy']>=baseline['Celeb-DF']['balanced_accuracy']+.03,
            'ffpp_balanced_accuracy_retained_within_2pp':candidate['FF++']['balanced_accuracy']>=max(baseline['FF++']['balanced_accuracy'],original['FF++']['balanced_accuracy'])-.02,
            'cdf_validation_auc_not_lower_by_more_than_1pp':candidate['Celeb-DF']['roc_auc']>=baseline['Celeb-DF']['roc_auc']-.01,
            'each_domain_validation_false_positives_at_most_10pct':all(m['false_positive_rate']<=.100001 for m in candidate.values() if m['false_positive_rate'] is not None)}
        gates[branch]={'eligible':all(checks.values()),'checks':checks}
    return gates


def verify(pair):
    manifest=json.loads((RUN/'manifest.json').read_text())
    candidates=[v for v in manifest['videos'] if v['split']=='val' and v['domain']=='Celeb-DF' and v.get('selected_primary_crops',0)>=3]
    examples=[sorted([v for v in candidates if v['label']==label],key=lambda v:v['video_id'])[0] for label in (0,1)]
    results=[]
    for v in examples:
        measured=pair(v['video_path'])
        for name,checkpoint,temporal,motion,frequency in [('baseline',ROOT/'runs/spatial_full_local_fresh_v1/selected.pt',ROOT/'runs/temporal_gru_v1',ROOT/'runs/motion_upgrade_hybrid_v1/model.json',ROOT/'runs/frequency_fft_v1/report.json'),
            ('candidate',RUN/'spatial/selected.pt',RUN/'temporal',RUN/'motion/model.json',None)]:
            reference=predict_video(Path(v['video_path']),checkpoint,torch.device('cpu'),temporal_run=temporal,motion_model=motion,frequency_report=frequency)
            for branch in BRANCHES:
                if name=='candidate' and branch=='frequency':continue
                target=reference['branches'][branch]['score'];value=measured['scores'][name][branch]
                assert (target is None)==(value is None),(v['video_id'],name,branch)
                if target is not None:np.testing.assert_allclose(value,target,atol=1e-4,rtol=1e-4)
        results.append({'video_id':v['video_id'],'passed':True})
    write_json(RUN/'pair_verification.json',{'validation_only':True,'examples':results,
        'note':'Paired GPU batch scoring matches deployed CPU reference within 1e-4; candidate nonlinear frequency uses the unchanged extractor with its selected estimator.'})


def summarize_records(records,thresholds):
    output={}
    for name,cuts in thresholds.items():
        family='candidate' if name=='candidate' else 'baseline';output[name]={}
        for branch,threshold in cuts.items():
            rows=[{**r['video'],'score':r['prediction']['scores'][family][branch]} for r in records if r['prediction']['scores'][family][branch] is not None]
            output[name][branch]={'metrics':metrics(rows,threshold),'covered':len(rows),'expected':len(records),
                'unavailable':[r['video']['video_id'] for r in records if r['prediction']['scores'][family][branch] is None],'scores':rows}
    return output


def main():
    OUT.mkdir(exist_ok=True);records_dir=OUT/'records';records_dir.mkdir(exist_ok=True)
    if (OUT/'report.json').exists():print('Preserving completed fresh-holdout report.',flush=True);return
    reports={b:json.loads((RUN/b/'report.json').read_text()) for b in BRANCHES}
    pair=PairPredictor(OUT/'shared_cache')
    if not (RUN/'pair_verification.json').exists():verify(pair)
    gates=validation_gate(reports);write_json(RUN/'validation_gate.json',gates)
    thresholds={'candidate':{b:reports[b]['threshold'] for b in BRANCHES},
        'baseline_recalibrated':{b:reports[b]['baseline_recalibrated_threshold'] for b in BRANCHES},
        'baseline_original':{'spatial':pair.cutoffs['baseline']['spatial'],'temporal':pair.cutoffs['baseline']['temporal'],
            'frequency':pair.frequency_old['metrics']['overall']['threshold'],
            'motion':float(__import__('joblib').load(ROOT/'runs/motion_upgrade_hybrid_v1/aggregate.joblib')['threshold'])}}
    protocol=json.loads((RUN/'protocol.json').read_text());videos=[v for v in protocol['videos'] if v['split']=='test']
    lock={'files_sha256':model_files(),'thresholds':thresholds,'validation_gates':gates,
        'holdout_ids':[v['video_id'] for v in videos],'rule':'No new fitting, calibration or model choice after this seal; all four validation-selected candidates compared on the same fresh source-group test.'}
    lock_path=OUT/'selection_lock.json'
    if lock_path.exists():assert json.loads(lock_path.read_text())==lock,'Frozen inputs changed'
    else:
        assert all(not Path(v['video_path']).exists() for v in videos),'Reserved holdout was prepared before sealing'
        write_json(lock_path,lock)
    metadata=[];old_hashes={v['video_sha256'] for v in json.loads((RUN/'manifest.json').read_text())['videos']}
    with zipfile.ZipFile(ROOT/'Celeb-DF-v2.zip') as z:
        for v in videos:
            member=PurePosixPath(v['member']);assert not member.is_absolute() and '..' not in member.parts
            content=z.read(v['member']);target=Path(v['video_path']);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert target.read_bytes()==content
            else:target.write_bytes(content)
            sha=digest(target);assert sha not in old_hashes,'Exact duplicate crossed into fresh test'
            metadata.append({**v,'video_sha256':sha})
    write_json(OUT/'manifest.json',{'videos':metadata,'selection_lock_sha256':digest(lock_path)})
    completed=[]
    for v in metadata:
        path=records_dir/(digest(v['video_path'])+'.json')
        if path.exists():record=json.loads(path.read_text());assert record['video']==v
        else:record={'video':v,'prediction':pair(v['video_path'])};write_json(path,record)
        completed.append(record)
        write_json(OUT/'status.json',{'state':'evaluating','completed':len(completed),'expected':len(metadata)})
        print('Fresh source-holdout paired evaluation',len(completed),'/',len(metadata),flush=True)
    assert model_files()==lock['files_sha256']
    scores=summarize_records(completed,thresholds)
    comparisons={}
    for branch in BRANCHES:
        baseline={r['video_id']:r for r in scores['baseline_recalibrated'][branch]['scores']}
        candidate={r['video_id']:r for r in scores['candidate'][branch]['scores']}
        common=sorted(set(baseline)&set(candidate));old=[baseline[i] for i in common];new=[candidate[i] for i in common]
        om=metrics(old,thresholds['baseline_recalibrated'][branch])['overall'];nm=metrics(new,thresholds['candidate'][branch])['overall']
        comparisons[branch]={'common_coverage':len(common),'baseline_recalibrated':om,'candidate':nm,
            'balanced_accuracy_change_percentage_points':100*(nm['balanced_accuracy']-om['balanced_accuracy'])}
    report={'split':'fresh_source_group_test','expected':len(metadata),'groups':len({v['group_id'] for v in metadata}),
        'scores':scores,'paired_comparisons':comparisons,'validation_gates':gates,'selection_lock_sha256':digest(lock_path),
        'limitations':['New source clips within an adapted Celeb-DF domain; identities may recur across training and test.',
            'Only 32 genuine and 68 fake test inputs, clustered in 13 source components; uncertainty is substantial.',
            'Historical official test lists and related possible source clips were excluded before constructing this protocol.',
            'An independent external archive is reserved for a separate transfer assessment. No website update is implied by this report.']}
    write_json(OUT/'report.json',report);write_json(OUT/'status.json',{'state':'complete','completed':len(metadata),'expected':len(metadata)})
    print('COMPLETE fresh source-group comparison',comparisons,flush=True)


if __name__=='__main__':main()
