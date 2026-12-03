"""Check saved model predictions, coverage, source separation and frozen artifacts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from .full_ffpp import digest, write_json
from .predict_motion_shared import motion_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run/'report.json').read_text())
    metadata = json.loads((args.run/'model.json').read_text())
    mouth_directory = None
    if metadata.get('format') == 'motion_upgrade_hybrid_v1':
        parent_report = json.loads(Path(metadata['base_model']).with_name('report.json').read_text())
        mouth_report = json.loads(Path(metadata['mouth_model']).with_name('report.json').read_text())
        records_path = Path(parent_report['feature_directory'])/'records'
        mouth_directory = Path(mouth_report['feature_directory'])
    else:
        records_path = Path(report['feature_directory'])/'records'
    records = [json.loads(p.read_text()) for p in sorted(records_path.glob('*.json'))]
    by_id = {r['video']['video_id']: r for r in records}
    group_sets = {}
    for split in ('train', 'val', 'external_val'):
        group_sets[split] = {r['video']['group_id'] for r in records if r['video']['split'] == split}
    assert not group_sets['train'] & (group_sets['val'] | group_sets['external_val'])
    assert all(r['video']['split'] != 'test' for r in records)
    matched = []
    for row in report['validation_scores'][:6]:
        record = by_id[row['video_id']]
        if mouth_directory is not None:
            from .extract_motion_upgrade import digest_text
            speech = json.loads((mouth_directory/(digest_text(row['video_id'])+'.json')).read_text())
            record['mouth_embeddings'] = speech['windows']
        if record.get('arrays_path'):
            assert digest(record['arrays_path']) == record['arrays_sha256']
            sequences = np.load(record['arrays_path'], allow_pickle=False)['sequences']
            for window, values in zip(record['windows'], sequences, strict=True):
                window['sequence'] = values.tolist()
        result = motion_result(record, args.run/'model.json')
        np.testing.assert_allclose(result['score'], row['score'], atol=1e-7)
        for check in result['classifiers']:
            if check['status'] != 'complete':
                continue
            target = next(v['score'] for v in report['classifiers'][check['key']]['validation_scores'] if v['video_id'] == row['video_id'])
            np.testing.assert_allclose(check['score'], target, atol=1e-7)
        matched.append(row['video_id'])
    coverage = Counter((r['video']['split'], r['video']['manipulation_type'], bool(r['windows'])) for r in records)
    source = args.run/'source'; source.mkdir(exist_ok=True)
    hashes, current_hashes = {}, {}
    for name in ('motion_shared.py', 'motion_learning.py', 'train_motion_upgrade.py',
                 'predict_motion_shared.py', 'motion.py', 'motion_measurements.py',
                 'face_tracking.py', 'video_utils.py', 'mouth_speech.py',
                 'mouth_motion_predict.py', 'train_mouth_motion.py', 'train_motion_hybrid.py'):
        path = Path(__file__).with_name(name)
        current_hashes[name] = digest(path)
        snapshot = source/name
        if not snapshot.exists():
            shutil.copy2(path, snapshot)
        hashes[name] = digest(snapshot)
    result = {'test_evaluated': False, 'source_groups_disjoint': True,
        'saved_predictions_match': matched,
        'coverage_counts': [{'split': k[0], 'method': k[1], 'has_windows': k[2], 'count': v} for k, v in coverage.items()],
        'source_sha256': hashes, 'current_runtime_source_sha256': current_hashes}
    write_json(args.run/'verification.json', result)
    print('Verified saved named and aggregate predictions on', len(matched), 'validation clips; source groups separate; test untouched.')


if __name__ == '__main__':
    main()
