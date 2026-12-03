"""Versioned experiment policy for robustness steps 1–4, without branch fusion."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .full_ffpp import digest, write_json
from .transfer_common import metrics, cutoff, selection_loss

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'runs/robust_v2'
PARENT = ROOT/'runs/transfer_v1'
SEED = 20261127


def inventory():
    value = json.loads((PARENT/'manifest.json').read_text())
    assert all(v['split'] in ('train', 'val') for v in value['videos'])
    return value


def lock_config(path, config):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert json.loads(path.read_text()) == config, 'Experiment inputs changed: '+str(path)
    else:
        write_json(path, config)


def initialize():
    RUN.mkdir(exist_ok=True)
    m = inventory()
    config = {'format':'robustness_v2', 'seed':SEED,
        'manifest_sha256':digest(PARENT/'manifest.json'),
        'source_protocol_sha256':digest(PARENT/'protocol.json'),
        'split_counts':dict(Counter(v['split'] for v in m['videos'])),
        'scope':['motion coverage and partial-head scoring','source-related real/fake pairs',
            'self-blending augmentation','local/window frequency and motion subset experiments'],
        'no_branch_fusion':True, 'no_demo_replacement':True,
        'selection':'Training and validation only; all previous test datasets remain excluded from fitting.',
        'evaluation':'Celeb-DF fresh100 and DFD have already been examined. Replays are diagnostic, not new independent confirmation.',
        'threshold_rule':'One global cutoff per candidate, <=10% genuine validation FPR per domain.',
        'spatial_candidates':['matched_pairs','matched_pairs_blends'],
        'frequency_candidates':['logistic','boosted_7'],
        'frequency_pooling':['mean','upper_quartile'],
        'motion_subsets':'all, each leave-one-out, compact(blinking,lips,gaze,smoothness,mouth_speech), mouth only',
        'selection_metric':'Balanced domain loss, with unavailable cases assigned log(2) loss; coverage reported separately.'}
    lock_config(RUN/'protocol.json', config)
    return m


def objective(rows, videos):
    """Fixed neutral penalty for abstentions; no benefit from dropping hard cases."""
    by_id = {r['video_id']:r for r in rows}
    filled = [{**v, 'score':by_id[v['video_id']]['score'] if v['video_id'] in by_id else .5} for v in videos]
    return selection_loss(filled)


def describe(rows, videos):
    threshold, domains = cutoff(rows)
    return {'threshold':threshold, 'by_domain_cutoff':domains,
        'metrics':metrics(rows, threshold), 'covered':len(rows), 'expected':len(videos),
        'unavailable':[v['video_id'] for v in videos if v['video_id'] not in {r['video_id'] for r in rows}],
        'selection_loss_with_abstentions':objective(rows, videos)}


def select_tracks(owners, scores):
    """Any visible face can be manipulated; max of per-track window means."""
    from collections import defaultdict
    grouped = defaultdict(list); videos = {}
    for owner, score in zip(owners, scores, strict=True):
        grouped[(owner['video_id'], owner.get('track_id',0))].append(float(score)); videos[owner['video_id']] = owner
    by_video = defaultdict(list)
    for (video, track), values in grouped.items():
        by_video[video].append(float(np.mean(values)))
    return [{**videos[key], 'score':max(values)} for key, values in by_video.items()]
