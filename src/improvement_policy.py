"""Predeclared, source-separated branch and fusion improvement campaign."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .full_ffpp import digest,write_json
from .robust_common import lock_config

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/improve_v4'
PARENT=ROOT/'runs/transfer_v1'
ENCODER=ROOT/'runs/robust_v2/spatial/matched_pairs/selected.pt'
SEED=20261201


def initialize():
    RUN.mkdir(exist_ok=True)
    manifest=json.loads((PARENT/'manifest.json').read_text())
    assert all(v['split'] in ('train','val') for v in manifest['videos'])
    rng=np.random.default_rng(SEED);assignment={}
    for domain in sorted({v['domain'] for v in manifest['videos']}):
        groups=sorted({v['group_id'] for v in manifest['videos'] if v['domain']==domain and v['split']=='val'})
        rng.shuffle(groups);a=max(1,round(len(groups)*.4));b=max(1,round(len(groups)*.4))
        for i,g in enumerate(groups):assignment[(domain,g)]='branch_selection' if i<a else 'fusion_fit' if i<a+b else 'calibration'
    videos=[{**v,'partition':'train' if v['split']=='train' else assignment[(v['domain'],v['group_id'])]} for v in manifest['videos']]
    assert not {v['video_sha256'] for v in videos if v['partition']=='train'} & {v['video_sha256'] for v in videos if v['partition']!='train'}
    protocol={'format':'improve_v4','seed':SEED,'manifest_sha256':digest(PARENT/'manifest.json'),
        'encoder_sha256':digest(ENCODER),'partitions':dict(Counter(v['partition'] for v in videos)),
        'scope':['spatial regularized heads on matched-pair encoder','fresh GRU and delta-feature GRU',
                 'learned DCT/FFT/residual CNN','partial-evidence motion aggregate from training OOF head scores',
                 'quality-aware fusion and aligned-window evidence summaries'],
        'selection':'New branch fitting uses train only; branch/epoch selection uses branch_selection only; fusion uses fusion_fit only; final calibration uses calibration only.',
        'legacy_caveat':'Existing parent models previously used the complete original validation split. New partitions do not make legacy checkpoints independently validated.',
        'test_rule':'Previously examined FF++, Celeb-DF and DFD excluded from fitting and choices. Replays are diagnostic only.',
        'no_new_datasets':True,'no_resnet50':True,'no_commit_or_push':True,
        'deployment':'Only validation-selected, runtime-verified changes can replace demo models. Failed candidates remain experiments.',
        'branch_candidates':{'spatial':['linear_anchor','small_mlp'],'temporal':['gru','delta_gru'],
            'frequency':['spectrum_cnn'],'motion':['regularized_partial_logistic','small_partial_boosted']},
        'fusion_candidates':['current_fusion','constant_recalibration','quality_conditioned_gate','small_quality_boosted'],
        'maximum_branch_epochs':20,'patience':3,'calibration_genuine_fpr_target':.15}
    lock_config(RUN/'protocol.json',protocol)
    lock_config(RUN/'manifest.json',{'videos':videos,'samples':manifest['samples']})
    return {'videos':videos,'samples':manifest['samples']}


def status(stage,**details):write_json(RUN/'status.json',{'stage':stage,**details})
