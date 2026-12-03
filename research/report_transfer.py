"""Describe frozen transfer tests without selecting models or changing cutoffs."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .full_ffpp import digest, write_json
from .transfer_common import metrics

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/transfer_v1'
BRANCHES = ('spatial', 'temporal', 'frequency', 'motion')


def paired_interval(old, new, old_cutoff, new_cutoff, repeats=2000):
    """Resample entire source components, preserving paired model observations."""
    old = {v['video_id']: v for v in old}
    new = {v['video_id']: v for v in new}
    common = sorted(old.keys() & new.keys())
    groups = defaultdict(lambda: np.zeros((2, 4), dtype=np.int64))
    for key in common:
        a, b = old[key], new[key]
        assert a['label'] == b['label'] and a['group_id'] == b['group_id']
        for model, row, cutoff in ((0, a, old_cutoff), (1, b, new_cutoff)):
            # TN, FP, FN, TP.
            groups[a['group_id']][model, 2 * row['label'] + int(row['score'] >= cutoff)] += 1
    if not groups:
        return {'common_coverage': 0, 'source_groups': 0, 'interval': None}
    counts = np.stack(list(groups.values()))
    rng = np.random.default_rng(20261126)
    changes = []
    for _ in range(repeats):
        values = counts[rng.integers(0, len(counts), len(counts))].sum(axis=0)
        negative = values[:, 0] + values[:, 1]
        positive = values[:, 2] + values[:, 3]
        if np.any(negative == 0) or np.any(positive == 0):
            continue
        ba = .5 * (values[:, 0] / negative + values[:, 3] / positive)
        changes.append(100 * (ba[1] - ba[0]))
    return {'common_coverage': len(common), 'source_groups': len(groups),
            'balanced_accuracy_change_95pct_interval_pp': np.quantile(changes, [.025, .975]).tolist() if changes else None,
            'valid_bootstrap_replicates': len(changes),
            'method': 'Paired source-component percentile bootstrap, 2000 replicates. Not identity-clustered.'}


def head_report(records):
    output = {}
    for family in ('baseline', 'candidate'):
        heads = defaultdict(list)
        cutoffs = {}
        for record in records:
            for head in record['prediction']['motion_classifiers'][family]:
                if head['score'] is None:
                    continue
                key = head['key']
                cutoff = head['decision_threshold']
                assert cutoffs.setdefault(key, cutoff) == cutoff
                heads[key].append({**record['video'], 'score': head['score']})
        output[family] = {}
        for key, rows in heads.items():
            score = metrics(rows, cutoffs[key])['overall']
            (_, fp), (_, tp) = score['confusion_matrix_true_rows_predicted_columns_0_1']
            real = sum(r['video']['label'] == 0 for r in records)
            fake = len(records) - real
            output[family][key] = {'metrics': score, 'covered': len(rows), 'expected': len(records),
                'genuine_unavailable': real - sum(v['label'] == 0 for v in rows),
                'fake_unavailable': fake - sum(v['label'] == 1 for v in rows),
                'detected_fraction_of_all_fake_inputs': tp / fake if fake else None,
                'false_flags_fraction_of_all_genuine_inputs': fp / real if real else None}
    return output


def describe(split):
    directory = RUN / split
    report_path = directory / 'report.json'
    if not report_path.exists():
        return None
    report = json.loads(report_path.read_text())
    lock = json.loads((directory / 'selection_lock.json').read_text())
    records = [json.loads(p.read_text()) for p in sorted((directory / 'records').glob('*.json'))]
    expected = report.get('expected', sum(map(int, report.get('class_counts', {}).values())))
    assert len(records) == expected
    intervals = {}
    for branch in BRANCHES:
        intervals[branch] = {}
        for baseline in ('baseline_original', 'baseline_recalibrated'):
            intervals[branch][baseline] = paired_interval(
                report['scores'][baseline][branch]['scores'],
                report['scores']['candidate'][branch]['scores'],
                lock['thresholds'][baseline][branch], lock['thresholds']['candidate'][branch])
    return {'source_report_sha256': digest(report_path), 'expected': len(records),
            'paired_uncertainty': intervals, 'motion_classifiers': head_report(records),
            'multiple_face_videos': sum(r['prediction'].get('multiple_face_samples', 0) > 0 for r in records),
            'note': 'Descriptive test results only. No fitting, threshold changes, or classifier removal based on these tests.'}


def pct(value):
    return '—' if value is None else f'{100 * value:.2f}%'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true', help='Write reports as each running evaluation completes.')
    args = parser.parse_args()
    if args.wait:
        for split in ('final', 'external'):
            while not (RUN / split / 'report.json').exists():
                time.sleep(30)
            write_reports()
        return
    write_reports()


def write_reports():
    output = RUN / 'summary'
    output.mkdir(exist_ok=True)
    supplements = {}
    lines = ['FakeOut transfer validation', '',
             'All test thresholds were frozen from validation. Accuracy alone is misleading on class-imbalanced data.',
             'Unavailable predictions are reported separately and never counted as correct.', '']
    for split, title in [('final', 'Fresh Celeb-DF source-group holdout'), ('external', 'Independent DFD archive')]:
        supplementary = describe(split)
        if supplementary is None:
            lines += [title + ': not complete.', '']
            continue
        supplements[split] = supplementary
        report = json.loads((RUN / split / 'report.json').read_text())
        lines += [title, 'Branch / model | covered | balanced accuracy | fake recall | genuine false-positive rate | AUC']
        for branch in BRANCHES:
            for family in ('baseline_original', 'baseline_recalibrated', 'candidate'):
                value = report['scores'][family][branch]
                m = value['metrics']['overall']
                lines.append(f"{branch} / {family} | {value['covered']}/{value['expected']} | "
                             f"{pct(m.get('balanced_accuracy'))} | {pct(m.get('recall'))} | "
                             f"{pct(m.get('false_positive_rate'))} | {pct(m.get('roc_auc'))}")
        lines += ['', 'Motion classifiers at their own pre-frozen cutoffs',
                  'Classifier / model | covered | balanced accuracy | fake recall | genuine false-positive rate']
        for family, heads in supplementary['motion_classifiers'].items():
            for key, value in heads.items():
                m = value['metrics']
                lines.append(f"{key} / {family} | {value['covered']}/{value['expected']} | "
                             f"{pct(m.get('balanced_accuracy'))} | {pct(m.get('recall'))} | {pct(m.get('false_positive_rate'))}")
        lines += ['', *report['limitations'], '']
    write_json(output / 'diagnostics.json', supplements)
    (output / 'results.txt').write_text('\n'.join(lines) + '\n')
    print('Transfer report written:', output / 'results.txt', flush=True)


if __name__ == '__main__':
    main()
