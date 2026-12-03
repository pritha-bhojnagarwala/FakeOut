"""Paired validation comparisons at matched false positives, without test access."""
import argparse
import json
from pathlib import Path

import numpy as np

from .full_ffpp import digest, write_json
from .motion_learning import balanced_bce
from .train_full_spatial import summarize
from .train_motion import threshold_at_fpr


def any_named_false_positive(report):
    votes = {}
    for head in report['classifiers'].values():
        if 'validation_scores' not in head:
            continue
        cutoff = head['metrics']['overall']['threshold']
        for row in head['validation_scores']:
            if row['label'] == 0:
                votes[row['video_id']] = votes.get(row['video_id'], False) or row['score'] >= cutoff
    return {'covered_authentic': len(votes), 'any_named_flag': sum(votes.values()),
            'rate': sum(votes.values())/len(votes) if votes else None}


def complementarity(candidate, baseline, identifiers):
    reference_path = Path('runs/frequency_dct_v1/validation_reference_flags.json')
    frequency_path = Path('runs/frequency_fft_v1/report.json')
    refs = json.loads(reference_path.read_text())
    frequency = json.loads(frequency_path.read_text())['results']['dct_fft']
    cutoff = frequency['metrics']['overall']['threshold']
    frequency_rows = {r['video_id']: r for r in frequency['validation_scores']}
    existing = set(refs['spatial']) | set(refs['temporal']) | {key for key, row in frequency_rows.items() if row['score'] >= cutoff}
    cleared = set(identifiers) & (frequency_rows.keys()-existing)
    def measure(report):
        threshold = report['aggregate']['overall']['threshold']
        flagged = {r['video_id'] for r in report['validation_scores'] if r['score'] >= threshold}
        return {'additional_fake_detections': sum(frequency_rows[key]['label'] == 1 for key in cleared & flagged),
                'additional_authentic_flags': sum(frequency_rows[key]['label'] == 0 for key in cleared & flagged)}
    return {'cohort': 'Intersection of candidate/baseline coverage and archived spatial/temporal/frequency validation outputs',
        'missed_by_existing_three_on_common_cohort': sum(frequency_rows[key]['label'] == 1 for key in cleared),
        'baseline': measure(baseline), 'candidate': measure(candidate),
        'reference_flags_sha256': digest(reference_path), 'frequency_report_sha256': digest(frequency_path),
        'note': 'Union-of-flags diagnostic at saved thresholds, not trained four-branch fusion performance.'}


def compare(candidate, baseline):
    new_map = {r['video_id']: r for r in candidate['validation_scores']}
    old_map = {r['video_id']: r for r in baseline['validation_scores']}
    ids = sorted(new_map.keys() & old_map.keys())
    new = [new_map[key] for key in ids]; old = [old_map[key] for key in ids]
    new_cutoff = threshold_at_fpr(new, .2175); old_cutoff = threshold_at_fpr(old, .2175)
    rows = []
    for key, a, b in zip(ids, old, new, strict=True):
        rows.append({'video_id': key, 'group_id': a['group_id'], 'label': a['label'],
                     'baseline_flag': a['score'] >= old_cutoff, 'candidate_flag': b['score'] >= new_cutoff})
    # Cluster resampling retains compression/method correlations within sources.
    groups = sorted({r['group_id'] for r in rows})
    values = []
    for group in groups:
        chunk = [r for r in rows if r['group_id'] == group]
        values.append([sum(r['label'] == 0 for r in chunk), sum(r['label'] == 1 for r in chunk),
            sum(r['label'] == 0 and not r['baseline_flag'] for r in chunk),
            sum(r['label'] == 1 and r['baseline_flag'] for r in chunk),
            sum(r['label'] == 0 and not r['candidate_flag'] for r in chunk),
            sum(r['label'] == 1 and r['candidate_flag'] for r in chunk)])
    matrix = np.asarray(values); rng = np.random.default_rng(2026); deltas = []
    for _ in range(2000):
        real, fake, old_tn, old_tp, new_tn, new_tp = matrix[rng.integers(len(groups), size=len(groups))].sum(0)
        if real and fake:
            deltas.append(.5*((new_tn-old_tn)/real+(new_tp-old_tp)/fake))
    named = {}
    for key, head in candidate['classifiers'].items():
        old_key = 'lips' if key == 'mouth_speech' else key
        parent = baseline['classifiers'].get(old_key)
        if parent is None or not head.get('validation_scores') or not parent.get('validation_scores'):
            continue
        head_rows = {r['video_id']: r for r in head['validation_scores']}
        parent_rows = {r['video_id']: r for r in parent['validation_scores']}
        common = sorted(head_rows.keys() & parent_rows.keys())
        a = [parent_rows[i] for i in common]; b = [head_rows[i] for i in common]
        named[key] = {'baseline_name': parent['name'], 'candidate_name': head['name'],
            'common_videos': len(common), 'baseline_full_coverage': len(parent_rows),
            'candidate_full_coverage': len(head_rows),
            'baseline': summarize(a, threshold_at_fpr(a, .1)),
            'candidate': summarize(b, threshold_at_fpr(b, .1))}
    return {'common_videos': len(ids), 'candidate_full_coverage': len(new_map), 'baseline_full_coverage': len(old_map),
        'baseline_common': summarize(old, old_cutoff), 'candidate_common': summarize(new, new_cutoff),
        'baseline_common_balanced_bce': balanced_bce(old), 'candidate_common_balanced_bce': balanced_bce(new),
        'paired_source_bootstrap_balanced_accuracy_delta_95pct': np.quantile(deltas, [.025, .975]).tolist(),
        'bootstrap_note': 'Descriptive validation interval at already-selected fixed thresholds; not an independent final-test confidence interval.',
        'new_fake_detections': sum(r['label'] == 1 and not r['baseline_flag'] and r['candidate_flag'] for r in rows),
        'lost_fake_detections': sum(r['label'] == 1 and r['baseline_flag'] and not r['candidate_flag'] for r in rows),
        'baseline_any_named_authentic_flags': any_named_false_positive(baseline),
        'candidate_any_named_authentic_flags': any_named_false_positive(candidate),
        'named_classifiers_at_matched_10pct_fpr': named,
        'complementarity_with_existing_three': complementarity(candidate, baseline, ids),
        'test_evaluated': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=Path('runs/motion_v2/report.json'))
    args = parser.parse_args()
    candidate = json.loads(args.candidate.read_text()); baseline = json.loads(args.baseline.read_text())
    result = compare(candidate, baseline)
    write_json(args.candidate.parent/'baseline_comparison.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('baseline_common', 'candidate_common')}, indent=2))


if __name__ == '__main__':
    main()
