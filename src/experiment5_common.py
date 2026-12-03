"""Five controlled follow-up experiments; no test data is used for decisions."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .full_ffpp import digest,write_json
from .robust_common import lock_config

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/experiments_v5'
PARENT=ROOT/'runs/improve_v4'
ENCODER=ROOT/'runs/robust_v2/spatial/matched_pairs/selected.pt'
BASE=ROOT/'runs/improve_v4/anchored/release/model.json'
SEED=20261202


def manifest():
    m=json.loads((PARENT/'manifest.json').read_text())
    assert all(v['split'] in ('train','val') for v in m['videos'])
    groups={};shas={}
    for v in m['videos']:
        for registry,key in [(groups,(v['domain'],v['group_id'])),(shas,v['video_sha256'])]:
            assert key not in registry or registry[key]==v['partition']
            registry[key]=v['partition']
    return m


def initialize():
    RUN.mkdir(exist_ok=True)
    m=manifest()
    lock_config(RUN/'protocol.json',{'format':'five_experiments_v5','seed':SEED,
        'manifest_sha256':digest(PARENT/'manifest.json'),'baseline_sha256':digest(BASE),
        'counts':dict(Counter(v['partition'] for v in m['videos'])),
        'experiments':['dense 8-Hz two-second GRU vs matched sparse GRU',
            'selective layer3/layer4 ResNet18 fine-tuning vs existing encoder',
            'same fine-tuning with label-independent JPEG/resize/blur/crop/brightness corruption',
            'aligned-window evidence fusion vs current video fusion',
            'uncertainty policy plus one automatic phase-shift targeted recheck'],
        'encoder_training':{'maximum_epochs':8,'patience':2,'frames_per_training_video_per_epoch':2,
            'selection_frames_per_video':4,'last_block_lr':.000006,'head_lr':.00003,
            'fresh_optimizer':True,'frozen_batchnorm':True},
        'dense':{'fps':8,'frames_per_window':16,'windows_per_video':2,'minimum_frames':8,
            'centres':'one-third and two-thirds of duration, shifted by 0.5 s on recheck',
            'face_association':'YuNet every sampled frame; contiguous primary track only; no interpolation'},
        'temporal':{'maximum_epochs':16,'patience':3,'hidden':64},
        'selection':'Train branches on train; epoch/candidate choices on branch_selection; grouped fusion CV on fusion_fit; frozen calibration only on calibration.',
        'legacy_validation_reuse':'All old development groups have already influenced parent selections. No fresh independence claim.',
        'test_rule':'No test videos, records or reports read before all candidate choices are frozen. Existing test replays are diagnostic only.',
        'deployment':'Retain old model unless held calibration FF++/CDF balanced accuracy is within 1pp, mean increases, loss decreases, coverage retained, and actual runtime parity passes.',
        'uncertainty':'Abstentions reported with coverage and full-denominator error rate, never counted as correct.',
        'no_new_datasets':True,'no_commit_or_push':True})
    return m


def status(stage,**kw):
    write_json(RUN/'status.json',{'stage':stage,**kw})
    print(stage,json.dumps(kw),flush=True)


def logit(p):
    p=np.clip(np.asarray(p,dtype=float),.0001,.9999)
    return np.log(p/(1-p))


def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-40,40)))
