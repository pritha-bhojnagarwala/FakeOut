"""Frozen diagnostic replay of previously examined tests; no fitting."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
from .full_ffpp import digest,write_json
from .predict_robust import RobustPredictor
from .robust_common import ROOT,RUN,PARENT
from .transfer_common import metrics

PREDICTOR=None


def frozen_files():
    paths=[RUN/'protocol.json',RUN/'extraction_config.json',RUN/'mouth/config.json',RUN/'spatial/selection_lock.json']
    for n in ('matched_pairs','matched_pairs_blends'):
        paths.extend(RUN/'spatial'/n/p for p in ('selected.pt','report.json','selection_lock.json'))
    for branch in ('frequency','motion'):
        paths.extend(RUN/branch/p for p in ('model.json','report.json','selection_lock.json'))
    paths.extend([RUN/'frequency/classifier.joblib',RUN/'motion/classifiers.joblib'])
    paths.extend(Path(__file__).with_name(n) for n in ('evaluate_robust.py','predict_robust.py','robust_common.py',
        'robust_motion_extract.py','robust_tracking.py','robust_motion_model.py','robust_frequency.py','robust_pairs.py'))
    return {str(p):digest(p) for p in paths}


def task(item):
    global PREDICTOR
    split,video=item;path=RUN/'evaluation'/split/'records'/(video['video_sha256']+'.json')
    if path.exists():
        saved=json.loads(path.read_text());assert saved['video']==video;return saved
    if PREDICTOR is None:PREDICTOR=RobustPredictor(RUN/'evaluation/cache')
    result={'video':video,'prediction':PREDICTOR(video)};write_json(path,result);return result


def main():
    out=RUN/'evaluation';out.mkdir(exist_ok=True)
    thresholds={'spatial_'+n:json.loads((RUN/'spatial'/n/'report.json').read_text())['threshold'] for n in ('matched_pairs','matched_pairs_blends')}
    thresholds.update({b:json.loads((RUN/b/'report.json').read_text())['threshold'] for b in ('frequency','motion')})
    config={'files_sha256':frozen_files(),'thresholds':thresholds,
        'warning':'All replay datasets were previously examined. These are diagnostic comparisons, not an untouched independent test.',
        'selection':'No changes to models, head subsets, or cutoffs after this seal. No branch fusion.'}
    from .robust_common import lock_config
    lock_config(out/'selection_lock.json',config)
    sets={}
    sets['celeb_replay']=json.loads((PARENT/'final/manifest.json').read_text())['videos']
    sets['dfd_replay']=json.loads((PARENT/'external/protocol.json').read_text())['videos']
    sets['ffpp_replay']=[{**v,'domain':'FF++'} for v in json.loads((ROOT/'data/spatial/full_local_v1/manifest.json').read_text())['videos'] if v['split']=='test']
    for split,videos in sets.items():
        destination=out/split;destination.mkdir(exist_ok=True);(destination/'records').mkdir(exist_ok=True)
        if (destination/'report.json').exists():continue
        write_json(destination/'manifest.json',{'videos':videos,'selection_lock_sha256':digest(out/'selection_lock.json')})
        records=[];failures=[]
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs={pool.submit(task,(split,v)):v for v in videos}
            for f in as_completed(jobs):
                try:records.append(f.result())
                except Exception as e:failures.append({'video_id':jobs[f]['video_id'],'error':repr(e)})
                if (len(records)+len(failures))%25==0:
                    write_json(destination/'status.json',{'state':'evaluating','completed':len(records),'expected':len(videos),'failures':failures})
                    print('Robust diagnostic replay',split,len(records),'/',len(videos),'errors',len(failures),flush=True)
        if failures:raise RuntimeError('Resolve diagnostic inference errors before reporting: '+str(failures[:3]))
        assert frozen_files()==config['files_sha256']
        scores={}
        for branch,cutoff in thresholds.items():
            rows=[{**r['video'],'score':r['prediction']['scores'][branch]} for r in records if r['prediction']['scores'][branch] is not None]
            scores[branch]={'metrics':metrics(rows,cutoff),'covered':len(rows),'expected':len(videos),'scores':rows}
        heads={}
        for key in records[0]['prediction']['motion_classifiers']:
            name=key['key'];rows=[];cut=None
            for r in records:
                h=next(h for h in r['prediction']['motion_classifiers'] if h['key']==name)
                if h['score'] is not None:rows.append({**r['video'],'score':h['score']});cut=h['decision_threshold']
            heads[name]={'metrics':metrics(rows,cut),'covered':len(rows),'expected':len(videos)} if rows else {'covered':0,'expected':len(videos)}
        write_json(destination/'report.json',{'split':split,'scores':scores,'motion_classifiers':heads,
            'selection_lock_sha256':digest(out/'selection_lock.json'),'independent_new_test':False,'limitations':[config['warning'],
            'Multi-person clips lack per-person manipulation labels. Named motion flags are learned associations, not verified physiological causes.']})
        write_json(destination/'status.json',{'state':'complete','completed':len(records),'expected':len(videos),'failures':[]})
    print('COMPLETE robustness diagnostic replays. Untouched-dataset confirmation remains outstanding.',flush=True)


if __name__=='__main__':main()
