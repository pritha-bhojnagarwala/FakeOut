"""Build the completed benchmark tables and overlap-aware motion comparisons."""
import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import torch

from .full_ffpp import digest, write_json
from .motion_learning import predict
from .train_full_spatial import summarize


ROOT=Path('runs/branch_evaluation_progress')
RUNS=['final_remaining_branches_v1','celeb_df_v1_frozen_v1','celeb_df_v2_frozen_v1']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1)
    required=[Path('runs')/r/'report.json' for r in RUNS]
    required += [Path('runs/motion_removal_frozen_v1')/(r+'_report.json') for r in RUNS]
    while not all(p.exists() for p in required):
        if not args.wait:raise FileNotFoundError('The frozen evaluations and motion comparisons are still running')
        time.sleep(30)
    result={'datasets':{},'motion_removal':{},'notes':[
        'All model weights and thresholds were fixed using training/validation before these evaluations.',
        'Covered-video accuracy excludes unavailable predictions; coverage must be considered.',
        'Removal effects are descriptive held-out ablations. Selecting a reduced model from them requires fresh confirmation data.',
        'Lip/audio alignment needs timing ground truth and is not measured by these video-level real/fake datasets.']}
    for run in RUNS:
        report=json.loads((Path('runs')/run/'report.json').read_text())
        branches=report['branches']
        if run==RUNS[0]:
            spatial=json.loads(Path('runs/spatial_full_local_fresh_v1/report.json').read_text())['test']['overall']
            temporal=json.loads(Path('runs/temporal_gru_v1/test_report.json').read_text())['temporal']['overall']
            branches={'spatial':{'metrics':spatial,'covered':2000},'temporal':{'metrics':temporal,'covered':2000},
                **{k:{**v,'metrics':v['metrics']['overall']} for k,v in branches.items()}}
        result['datasets'][run]={k:{'metrics':v['metrics'],'covered':v['covered']} for k,v in branches.items()}
        result['motion_removal'][run]=json.loads((Path('runs/motion_removal_frozen_v1')/(run+'_report.json')).read_text())
    overlap=json.loads((ROOT/'celeb_test_overlap.json').read_text())
    result['celeb_overlap']={k:v for k,v in overlap.items() if k!='shared'}
    shared={r['v2_id'] for r in overlap['shared']}
    lock_path=Path('runs/motion_removal_frozen_v1/selection_lock.json');lock=json.loads(lock_path.read_text())
    weights=lock_path.parent/'variants.joblib';assert digest(weights)==lock['variants_sha256']
    variants=joblib.load(weights)
    records=[json.loads(p.read_text()) for p in (Path('runs/celeb_df_v2_frozen_v1')/'predictions').glob('*.json')]
    fresh=[r for r in records if r['video']['video_id'] not in shared]
    covered=[]
    for r in fresh:
        motion=r['result']['branches']['motion']
        scores={c['key']:c['score'] for c in motion['classifiers'] if c['status']=='complete'}
        if all(k in scores for k in lock['full_keys']):covered.append((r,scores))
    tables={}
    for name,model in variants.items():
        matrix=np.array([[s[k] for k in model['keys']] for _,s in covered])
        scores=predict(model,matrix)
        rows=[{**r['video'],'score':float(s)} for (r,_),s in zip(covered,scores,strict=True)]
        tables[name]=summarize(rows,model['threshold'])['overall']
    result['v2_absent_from_v1']={'expected':len(fresh),'motion_common_coverage':len(covered),'motion_variants':tables,
        'note':'Absent from the v1 official test list by exact file hash; possible additional source/identity overlap remains.'}
    result['report_checksums']={str(p):digest(p) for p in required}
    ROOT.mkdir(exist_ok=True);write_json(ROOT/'results.json',result)
    text=['Frozen branch evaluations','=========================','',
        'Percentages apply to covered videos. Thresholds were not tuned on these tests.','']
    for dataset,branches in result['datasets'].items():
        text += [dataset,'Branch | Covered | Accuracy | Fake detection | False positives | Balanced accuracy']
        for branch,item in branches.items():
            m=item['metrics'];text.append(f"{branch} | {item['covered']} | {m['accuracy']*100:.2f}% | {m['recall']*100:.2f}% | {m['false_positive_rate']*100:.2f}% | {m['balanced_accuracy']*100:.2f}%")
        text.append('')
    text += ['Motion classifier removal effects','=================================',
        'All variants use identical covered cohorts and their frozen validation thresholds.',
        'Positive accuracy change alone is insufficient: consider fake detection and false positives too.','']
    for dataset,report in result['motion_removal'].items():
        text += [dataset,'Variant | Accuracy change (pp) | Detection change (pp) | False-positive change (pp)']
        for name,r in report['variants'].items():
            text.append(f"{name} | {r['accuracy_change_percentage_points']:+.2f} | {r['detection_change_percentage_points']:+.2f} | {r['false_positive_change_percentage_points']:+.2f}")
        text.append('')
        text += ['Standalone classifier | Covered | Detection | False positives | Balanced accuracy']
        for key,r in report['standalone_classifiers'].items():
            m=r['metrics'];text.append(f"{r['name']} | {r['covered']} | {m['recall']*100:.2f}% | {m['false_positive_rate']*100:.2f}% | {m['balanced_accuracy']*100:.2f}%")
        text.append('')
    text += [f"Celeb-DF v1/v2 share {len(shared)} exact test files. The v2-only-by-hash subset contains {len(fresh)} files.",
        'Its frozen motion comparison is included in results.json. V1/v2 are not wholly independent replications.','',*result['notes']]
    (ROOT/'results.txt').write_text('\n'.join(text)+'\n')
    write_json(ROOT/'summary_status.json',{'state':'complete','results':'results.json','readable_tables':'results.txt'})
    print('COMPLETE: results.json and results.txt include all four branches, ten named motion heads, removal effects, and overlap-aware results.',flush=True)


if __name__=='__main__':main()
