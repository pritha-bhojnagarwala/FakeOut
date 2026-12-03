from collections import Counter

import pytest

from src.full_ffpp import build_inventory


def test_all_methods_compressions_and_directions_stay_grouped():
    pairs = [[f'{2*i:03}', f'{2*i+1:03}'] for i in range(10)]
    rows = build_inventory(pairs, {'000', '001'}, test_pairs=2, val_pairs=2)
    assert len(rows) == 200
    assert len({r['video_id'] for r in rows}) == 200
    assert Counter(r['split'] for r in rows) == {'train': 120, 'val': 40, 'test': 40}
    assert Counter(r['label'] for r in rows) == {0: 40, 1: 160}
    source_splits = {}
    for row in rows:
        for source in row['source_ids']:
            assert source_splits.setdefault(source, row['split']) == row['split']
        if row['split'] == 'test':
            assert not set(row['source_ids']) & {'000', '001'}
    assert rows == build_inventory(pairs, {'000', '001'}, test_pairs=2, val_pairs=2)


def test_inventory_rejects_overlapping_sources_and_insufficient_unseen_pairs():
    with pytest.raises(ValueError, match='disjoint'):
        build_inventory([['000', '001'], ['001', '002']], set(), test_pairs=1, val_pairs=1)
    pairs = [[f'{2*i:03}', f'{2*i+1:03}'] for i in range(5)]
    with pytest.raises(ValueError, match='Insufficient'):
        build_inventory(pairs, {p[0] for p in pairs}, test_pairs=1, val_pairs=1)


def test_loss_weight_is_balanced_by_method_and_video_despite_frame_counts():
    from src.train_full_spatial import sample_loss_weights
    videos, samples = [], []
    methods = ['youtube', 'Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
    for i, method in enumerate(methods):
        for j in range(i + 1):
            key = f'{method}:{j}'
            videos.append({'video_id': key, 'manipulation_type': method, 'label': int(i > 0)})
            samples.extend([{'video_id': key}] * (j + 1))
    weights = sample_loss_weights(samples, videos)
    assert weights.mean().item() == pytest.approx(1.)
    for method in methods:
        keys = {v['video_id'] for v in videos if v['manipulation_type'] == method}
        mass = sum(float(w) for s, w in zip(samples, weights) if s['video_id'] in keys) / len(samples)
        assert mass == pytest.approx(.5 if method == 'youtube' else .125)


def test_capping_keeps_every_video_and_varies_training_frames_reproducibly():
    from src.train_full_spatial import capped_indices
    samples = [{'video_id': str(v)} for v in range(3) for _ in range(20)]
    selected = capped_indices(samples, 8)
    assert Counter(samples[i]['video_id'] for i in selected) == {'0': 8, '1': 8, '2': 8}
    assert capped_indices(samples, 8, 42) == capped_indices(samples, 8, 42)
    assert capped_indices(samples, 8, 42) != capped_indices(samples, 8, 43)


def test_threshold_does_not_exploit_four_to_one_class_imbalance():
    from src.train_full_spatial import select_threshold
    methods = ['youtube', 'Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
    rows = [{'video_id': m, 'manipulation_type': m, 'label': int(i > 0), 'score': .3 if i == 0 else .6}
            for i, m in enumerate(methods)]
    result = select_threshold(rows)
    assert .3 < result['threshold'] <= .6
    assert min(result['category_recalls_order_youtube_then_four_methods']) == 1.


def test_insufficient_faces_are_abstentions_instead_of_fake_negatives():
    from src.train_full_spatial import video_rows
    videos = [{'video_id': 'a', 'label': 1, 'group_id': 'g', 'manipulation_type': 'Deepfakes', 'compression': 'c40'}]
    rows, missing = video_rows([{'video_id': 'a'}] * 2, [.9, .9], videos)
    assert not rows
    assert missing[0]['crops'] == 2
