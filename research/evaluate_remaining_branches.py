"""Evaluate frozen frequency and hybrid motion models on the locked FF++ test."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
import torch

from .full_ffpp import digest, write_json
from .motion import LANDMARKER
from .motion_shared import extract_shared
from .mouth_speech import WEIGHTS, load_encoder, encode
from .predict_motion_shared import motion_result
from .train_frequency_fft import extract as frequency_extract
from .train_full_spatial import summarize

ROOT = Path(__file__).resolve().parents[1]


def identifier(video):
    return hashlib.sha256(video['video_id'].encode()).hexdigest()


def prepare(job):
    video, destination = job
    torch.set_num_threads(1)
    directory = Path(destination)
    key = identifier(video)
    target = directory/(key+'.json')
    if target.exists():
        saved = json.loads(target.read_text())
        if saved['video'] != video or digest(saved['mouth_arrays']) != saved['mouth_arrays_sha256']:
            raise ValueError('Cached test features changed')
        return str(target)
    if digest(video['video_path']) != video['video_sha256']:
        raise ValueError('Test video changed')
    data = extract_shared(video['video_path'], mode='dense', include_mouth=True)
    candidates = [i for i, w in enumerate(data['windows'])
        if data['mouths'][i].shape == (29, 96, 96)
        and (w['samples']-1)/(w['end_seconds']-w['start_seconds']) >= 23]
    chosen = [candidates[i] for i in np.unique(np.linspace(0, len(candidates)-1, min(3, len(candidates))).astype(int))] if candidates else []
    clips = [data['mouths'][i] for i in chosen]
    data.pop('mouths')
    for window in data['windows']:
        window['sequence'] = np.asarray(window['sequence'], dtype='float32').tolist()
    arrays = directory/(key+'.npz')
    temporary = directory/(key+'.tmp.npz')
    np.savez_compressed(temporary, clips=np.asarray(clips, dtype='uint8'))
    temporary.replace(arrays)
    frequency = frequency_extract(video)
    write_json(target, {'video': video, 'motion_data': data,
        'mouth_indices': chosen, 'mouth_arrays': str(arrays.resolve()),
        'mouth_arrays_sha256': digest(arrays),
        'frequency_features': frequency.tolist() if frequency is not None else None})
    return str(target)


def frozen_files():
    files = [Path('data/spatial/full_local_v1/manifest.json'), Path('data/ffpp_full_v1/protocol.json'),
        Path('runs/frequency_fft_v1/report.json'), Path('runs/motion_upgrade_hybrid_v1/model.json'),
        Path('runs/motion_upgrade_hybrid_v1/aggregate.joblib'),
        Path('runs/motion_upgrade_dense_heads_v1/model.json'), Path('runs/motion_upgrade_dense_heads_v1/classifiers.joblib'),
        Path('runs/motion_mouth_speech_head_v1/model.json'), Path('runs/motion_mouth_speech_head_v1/classifier.joblib'),
        WEIGHTS, LANDMARKER]
    files += [Path(__file__).with_name(n) for n in ('evaluate_remaining_branches.py', 'motion_shared.py',
        'motion.py', 'motion_measurements.py', 'face_tracking.py', 'video_utils.py', 'mouth_speech.py',
        'mouth_motion_predict.py', 'predict_motion_shared.py', 'motion_learning.py', 'train_mouth_motion.py',
        'train_frequency_fft.py', 'train_frequency.py', 'train_frequency_context.py', 'train_full_spatial.py')]
    files += list((ROOT/'third_party/lipreading/lipreading').rglob('*.py'))
    return {str(f.resolve()): digest(f) for f in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/final_remaining_branches_v1'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    records = args.output/'features'; records.mkdir(exist_ok=True)
    predictions = args.output/'predictions'; predictions.mkdir(exist_ok=True)
    manifest = json.loads(Path('data/spatial/full_local_v1/manifest.json').read_text())
    protocol = json.loads(Path('data/ffpp_full_v1/protocol.json').read_text())
    assert manifest['protocol_sha256'] == digest('data/ffpp_full_v1/protocol.json')
    expected = {v['video_id']: v for v in protocol['videos']}
    videos = [v for v in manifest['videos'] if v['split'] == 'test']
    assert len(videos) == 2000
    development = {v['group_id'] for v in manifest['videos'] if v['split'] != 'test'}
    assert not development & {v['group_id'] for v in videos}
    for v in videos:
        assert all(v[k] == expected[v['video_id']][k] for k in ('group_id', 'source_ids', 'split', 'label'))
    frequency = json.loads(Path('runs/frequency_fft_v1/report.json').read_text())['results']['dct_fft']
    frequency_threshold = frequency['metrics']['overall']['threshold']
    model_path = Path('runs/motion_upgrade_hybrid_v1/model.json')
    thresholds = {'frequency': frequency_threshold,
        'motion': json.loads(Path('runs/motion_upgrade_hybrid_v1/report.json').read_text())['aggregate']['overall']['threshold']}
    lock = {'files_sha256': frozen_files(), 'thresholds': thresholds,
        'test_ids_sha256': hashlib.sha256(json.dumps([v['video_id'] for v in videos]).encode()).hexdigest(),
        'selection': 'Previously deployed models; no fitting, threshold changes, or classifier selection on test.'}
    lock_path = args.output/'selection_lock.json'
    if lock_path.exists():
        if json.loads(lock_path.read_text()) != lock:
            raise ValueError('Frozen evaluation inputs changed')
    else:
        write_json(lock_path, lock)
        write_json(args.output/'started.json', {'utc': datetime.now(timezone.utc).isoformat()})
    if (args.output/'report.json').exists():
        print('Final report already complete; refusing to overwrite.', flush=True); return
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    encoder = load_encoder('cpu'); encoder.tcn = torch.nn.Identity(); encoder = encoder.to(device)
    print('Frozen FF++ test: 2000 videos; frequency DCT+FFT and deployed hybrid motion; encoder', device, flush=True)
    finished = []; failures = []; start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(prepare, (v, str(records))): v for v in videos}
        for future in as_completed(futures):
            video = futures[future]; path = predictions/(identifier(video)+'.json')
            try:
                feature_path = Path(future.result())
                if path.exists():
                    result = json.loads(path.read_text())
                    assert result['video'] == video and result['features_sha256'] == digest(feature_path)
                else:
                    record = json.loads(feature_path.read_text()); data = record['motion_data']
                    with np.load(record['mouth_arrays'], allow_pickle=False) as arrays:
                        clips = arrays['clips']
                    values = encode(encoder, clips, device) if len(clips) else []
                    data['mouth_embeddings'] = [{**{k: data['windows'][i][k] for k in ('start_seconds','end_seconds')},
                        'features': value.tolist()} for i,value in zip(record['mouth_indices'], values, strict=True)]
                    for w in data['windows']:
                        w['sequence'] = np.asarray(w['sequence'], dtype='float32')
                    motion = motion_result(data, model_path)
                    vector = record['frequency_features']; score = None
                    if vector is not None:
                        f = frequency['model']
                        score = float(expit(((np.asarray(vector)-f['mean'])/f['scale'])@f['coefficients']+f['intercept']))
                    result = {'video': video, 'frequency_score': score, 'motion': motion,
                        'features_sha256': digest(feature_path)}
                    write_json(path, result)
                finished.append(result)
            except Exception as error:
                failures.append({'video_id': video['video_id'], 'error': repr(error)})
                print('ERROR', failures[-1], flush=True)
            total = len(finished)+len(failures)
            if total % 25 == 0 or total == len(videos):
                write_json(args.output/'status.json', {'state':'evaluating','completed':len(finished),
                    'expected':len(videos),'failures':failures,'elapsed_seconds':time.monotonic()-start})
                print('Final evaluation',total,'/ 2000; failures',len(failures),'elapsed',round(time.monotonic()-start),'seconds',flush=True)
    if failures:
        raise RuntimeError('Test extraction failed; resume after resolving errors, do not omit failures')
    assert frozen_files() == lock['files_sha256']
    meta = lambda r: {k:r['video'][k] for k in ('video_id','group_id','label','manipulation_type','compression')}
    reports = {}
    for name, get in [('frequency',lambda r:r['frequency_score']),('motion',lambda r:r['motion']['score'])]:
        rows = [{**meta(r),'score':get(r)} for r in finished if get(r) is not None]
        reports[name] = {'metrics':summarize(rows,thresholds[name]),'covered':len(rows),
            'unavailable':[r['video']['video_id'] for r in finished if get(r) is None], 'scores':rows}
    classifiers = {}
    for result in finished:
        for c in result['motion']['classifiers']:
            entry = classifiers.setdefault(c['key'],{'name':c['name'],'scores':[]})
            if c['status']=='complete':
                entry['threshold']=c['decision_threshold']; entry['scores'].append({**meta(result),'score':c['score']})
    for c in classifiers.values():
        c['metrics']=summarize(c['scores'],c['threshold']);c['covered']=len(c['scores'])
    report = {'split':'test','expected':2000,'selection_lock_sha256':digest(lock_path),'branches':reports,
        'motion_classifiers':classifiers,'failures':[], 'limitations':[
            'Covered-video metrics exclude abstentions; unavailable IDs are reported.',
            'Frequency and motion test was previously unseen by these classifiers; spatial and temporal previously evaluated this same split.',
            'Lip/audio check cannot be evaluated on silent FF++; no test-driven removal or tuning is performed.']}
    write_json(args.output/'report.json',report)
    for name, r in reports.items(): print(name,r['metrics']['overall'],flush=True)
    write_json(args.output/'status.json',{'state':'complete','completed':2000,'expected':2000,'failures':[]})
    print('COMPLETE frozen final tests. Website models unchanged.',flush=True)


if __name__ == '__main__':
    main()
