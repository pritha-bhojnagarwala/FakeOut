"""Replay frozen fusion once on existing test inventories; never refit here."""
import json
from pathlib import Path
import time

import joblib
import numpy as np

from .full_ffpp import digest, write_json
from .fusion import BRANCHES, FusionPredictor, predict
from .recovery_common import replay_sets
from .report_transfer import paired_interval
from .robust_common import lock_config
from .train_fusion import RUN, ROOT, TRANSFER, PATHS, threshold, predict_rows
from .transfer_common import metrics


def inventory(split, videos):
    if split != 'ffpp_replay':
        directory = TRANSFER/('final' if split == 'celeb_replay' else 'external')/'records'
        cached = {r['video']['video_id']: r for p in directory.glob('*.json') for r in [json.loads(p.read_text())]}
        rows = []
        for v in videos:
            r = cached[v['video_id']]
            assert r['video']['video_sha256'] == v['video_sha256']
            rows.append({**v, 'branch_scores': [r['prediction']['scores']['baseline'][b] for b in BRANCHES]})
        return rows
    spatial = {r['video_id']: r for r in json.loads((ROOT/'runs/spatial_full_local_fresh_v1/report.json').read_text())['test_videos']}
    temporal = {r['video_id']: r for r in json.loads((ROOT/'runs/temporal_gru_v1/test_report.json').read_text())['test_videos']}
    directory = ROOT/'runs/final_remaining_branches_v1/predictions'
    others = {r['video']['video_id']: r for p in directory.glob('*.json') for r in [json.loads(p.read_text())]}
    rows = []
    for v in videos:
        a, b, c = spatial.get(v['video_id']), temporal.get(v['video_id']), others[v['video_id']]
        assert c['video']['video_sha256'] == v['video_sha256']
        for r in (a,b):
            if r is not None:assert r['label'] == v['label']
        rows.append({**v, 'branch_scores': [a['score'] if a else None, b['score'] if b else None, c['frequency_score'], c['motion']['score']]})
    return rows


def mean_rows(rows):
    return [{**r, 'score': float(np.mean([s for s in r['branch_scores'] if s is not None]))}
            for r in rows if sum(s is not None for s in r['branch_scores']) >= 2]


def summary(scored, cutoff, videos):
    result = {'metrics': metrics(scored, cutoff), 'covered': len(scored), 'expected': len(videos)}
    matrix = result['metrics']['overall']['confusion_matrix_true_rows_predicted_columns_0_1']
    result['detected_fraction_of_all_fake_inputs'] = matrix[1][1] / sum(v['label'] for v in videos)
    result['unavailable'] = [v['video_id'] for v in videos if v['video_id'] not in {r['video_id'] for r in scored}]
    return result


def main():
    out = RUN/'evaluation'; out.mkdir(exist_ok=True)
    model = json.loads((RUN/'model.json').read_text())
    selected = json.loads((RUN/'selection_lock.json').read_text())
    assert digest(RUN/'model.json') == selected['model_sha256']
    predictor = FusionPredictor(RUN/'model.json', PATHS)
    for p, sha in selected['source_sha256'].items():assert digest(ROOT/p) == sha
    development = json.loads((RUN/'development_manifest.json').read_text())['videos']
    calibration = [r for r in development if r['fusion_partition'] == 'calibration']
    mean_cut = threshold(mean_rows(calibration))
    cuts = {'spatial': json.loads((ROOT/'runs/spatial_full_local_fresh_v1/selection_lock.json').read_text())['threshold'],
            'temporal': json.loads((ROOT/'runs/temporal_gru_v1/test_selection_lock.json').read_text())['threshold'],
            'frequency': json.loads(PATHS['frequency'].read_text())['results']['dct_fft']['metrics']['overall']['threshold'],
            'motion': float(joblib.load(ROOT/'runs/motion_upgrade_hybrid_v1/aggregate.joblib')['threshold'])}
    sealed = {'model_sha256': digest(RUN/'model.json'), 'training_selection_lock_sha256': digest(RUN/'selection_lock.json'),
              'evaluation_source_sha256': digest(Path(__file__)), 'mean_threshold': mean_cut, 'branch_thresholds': cuts,
              'calibration_manifest_sha256': digest(RUN/'development_manifest.json'),
              'test_rule': 'All fitting/choices complete before opening cached test scores. These datasets were previously examined; results are diagnostic, not independent confirmation.'}
    lock_config(out/'selection_lock.json', sealed)
    text = ['Frozen four-branch fusion results', sealed['test_rule'], '',
            'Dataset | model | coverage | accuracy | balanced accuracy | fake recall | genuine FPR']
    for split, videos in replay_sets().items():
        rows = inventory(split, videos)
        # This fusion development comes exclusively from the old base validation split.
        assert not {v['video_sha256'] for v in development} & {v['video_sha256'] for v in videos}
        assert not {(v['domain'],v['group_id']) for v in development} & {(v['domain'],v['group_id']) for v in videos}
        fused = predict_rows(model, rows)
        results = {'fusion': summary(fused, model['threshold'], videos),
                   'simple_mean': summary(mean_rows(rows), mean_cut, videos)}
        comparisons = {}
        for i, b in enumerate(BRANCHES):
            scored = [{**r, 'score': r['branch_scores'][i]} for r in rows if r['branch_scores'][i] is not None]
            results[b] = summary(scored, cuts[b], videos)
            common = {r['video_id'] for r in fused} & {r['video_id'] for r in scored}
            a = [r for r in scored if r['video_id'] in common]
            c = [r for r in fused if r['video_id'] in common]
            comparisons[b] = {'common_coverage': len(common), 'branch': metrics(a, cuts[b])['overall'],
                              'fusion': metrics(c, model['threshold'])['overall'],
                              'uncertainty': paired_interval(a, c, cuts[b], model['threshold'])}
        stress = {b: summary(predict_rows(model, rows, i), model['threshold'], videos) for i,b in enumerate(BRANCHES)}
        write_json(out/(split+'.json'), {'results': results, 'paired_comparisons': comparisons, 'missing_branch_stress': stress,
                                        'scores': fused, 'independent_new_test': False, 'selection_lock_sha256': digest(out/'selection_lock.json')})
        for name, r in results.items():
            m = r['metrics']['overall']
            def pct(value):return '—' if value is None else f'{value*100:.2f}%'
            text.append(f"{split} | {name} | {r['covered']}/{r['expected']} | {pct(m['accuracy'])} | {pct(m['balanced_accuracy'])} | {pct(m['recall'])} | {pct(m['false_positive_rate'])}")
        print('Fusion frozen diagnostic replay',split,results['fusion'],flush=True)
    (RUN/'results.txt').write_text('\n'.join(text)+'\n')
    write_json(RUN/'completion.json', {'state': 'complete', 'model_sha256': digest(RUN/'model.json'), 'website_deployed': False})
    # Plain NumPy runtime is deliberately negligible compared with video decoding.
    sample = calibration[:min(100,len(calibration))]
    started = time.perf_counter()
    for _ in range(100):predict(model, [r['branch_scores'] for r in sample])
    write_json(RUN/'runtime_benchmark.json', {'milliseconds_per_video_batched': (time.perf_counter()-started)*1000/100/len(sample),
                                            'model_bytes': (RUN/'model.json').stat().st_size})
    print('COMPLETE frozen fusion evaluation',flush=True)


if __name__ == '__main__':main()
