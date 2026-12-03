"""Compare development candidates including independent genuine-domain false alarms."""
import json
from pathlib import Path

import joblib
import numpy as np

from .compare_motion_upgrade import compare
from .full_ffpp import write_json
from .motion_learning import balanced_bce, predict
from .predict_motion_shared import logistic


def external_scores(model_path, records):
    model = json.loads(model_path.read_text())
    upgraded = model.get('format') == 'motion_upgrade_v1'
    bundle = joblib.load(model_path.parent/'classifiers.joblib') if upgraded else None
    heads = bundle['heads'] if upgraded else model['classifiers']
    aggregate = bundle['aggregate'] if upgraded else model['aggregate']
    by_head = {}
    for key, head in heads.items():
        owners, values = [], []
        for record in records:
            for window in record['windows']:
                if key in window['features']:
                    owners.append(record['video']['video_id']); values.append(window['features'][key])
        scores = predict(head, np.array(values)) if upgraded else logistic(values, head)
        grouped = {}
        for identifier, value in zip(owners, scores, strict=True):
            grouped.setdefault(identifier, []).append(float(value))
        by_head[key] = {key: float(np.mean(values)) for key, values in grouped.items()}
    identifiers = sorted(set.intersection(*(set(by_head[key]) for key in aggregate['keys'])))
    values = np.array([[by_head[key][identifier] for key in aggregate['keys']] for identifier in identifiers])
    scores = predict(aggregate, values) if upgraded else logistic(values, aggregate)
    return {'count': len(scores), 'false_positive_rate': float(np.mean(scores >= aggregate['threshold'])),
            'scores': [{'video_id': key, 'score': float(value)} for key, value in zip(identifiers, scores, strict=True)]}


def main():
    baseline_path = Path('runs/motion_v2/report.json')
    baseline = json.loads(baseline_path.read_text())
    records = []
    for path in Path('runs/motion_upgrade_legacy_mix_v1/records').glob('*.json'):
        record = json.loads(path.read_text())
        if record['video']['split'] == 'external_val':
            records.append(record)
    if len(records) != 1000:
        raise ValueError('Independent genuine development extraction is incomplete')
    baseline_external = external_scores(baseline_path.with_name('model.json'), records)
    candidates = {}
    for name in ('motion_upgrade_legacy_heads_v2', 'motion_upgrade_legacy_mixed_heads_v1',
                 'motion_upgrade_dense_heads_v1', 'motion_upgrade_hybrid_v1'):
        path = Path('runs')/name
        report = json.loads((path/'report.json').read_text())
        comparison = compare(report, baseline)
        write_json(path/'baseline_comparison.json', comparison)
        if name == 'motion_upgrade_legacy_heads_v2':
            external = external_scores(path/'model.json', records)
        else:
            external = report.get('external_genuine')
        new_metric = comparison['candidate_common']['overall']
        old_metric = comparison['baseline_common']['overall']
        new_confusion = report['aggregate']['overall']['confusion_matrix_true_rows_predicted_columns_0_1']
        old_confusion = baseline['aggregate']['overall']['confusion_matrix_true_rows_predicted_columns_0_1']
        gates = {
            'coverage_retained': len(report['validation_scores']) >= .95*len(baseline['validation_scores']),
            'matched_detection_improved': new_metric['recall'] > old_metric['recall'],
            'matched_bce_improved': comparison['candidate_common_balanced_bce'] < comparison['baseline_common_balanced_bce'],
            'full_false_positive_budget_held': report['aggregate']['overall']['false_positive_rate'] <= baseline['aggregate']['overall']['false_positive_rate']+.005,
            'external_false_positives_not_worse': bool(external) and external['false_positive_rate'] <= baseline_external['false_positive_rate']+.01,
            'external_coverage_retained': bool(external) and external['count'] >= .95*baseline_external['count'],
            'all_input_fake_detections_not_lower': new_confusion[1][1] >= old_confusion[1][1],
            'all_input_authentic_false_flags_bounded': new_confusion[0][1] <= old_confusion[0][1]+4,
        }
        candidates[name] = {'eligible': all(gates.values()), 'gates': gates,
            'comparison': comparison, 'external_genuine': external, 'aggregate': report['aggregate']['overall']}
    eligible = [name for name, value in candidates.items() if value['eligible']]
    # This remains development selection; no final test is opened or scored.
    selected = min(eligible, key=lambda name: candidates[name]['comparison']['candidate_common_balanced_bce']) if eligible else 'motion_v2'
    result = {'selected_candidate': selected, 'baseline_external_genuine': baseline_external,
        'candidates': candidates, 'test_evaluated': False,
        'selection_note': 'Development selection using paired coverage, matched-FPR detection/BCE and external genuine coverage/false alarms. Pairwise cohorts differ; this is not a final-test ranking.'}
    write_json(Path('runs/motion_upgrade_v1/candidate_comparison.json'), result)
    print('Development candidate:', selected, flush=True)
    for name, value in candidates.items():
        print(name, 'eligible', value['eligible'], 'gates', value['gates'], flush=True)


if __name__ == '__main__':
    main()
