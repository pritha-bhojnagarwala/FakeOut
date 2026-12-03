"""Fixed protocol for motion fallback and encoder-compatible GRU recovery."""
import json
from pathlib import Path
from .full_ffpp import digest,write_json
from .robust_common import lock_config

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/recovery_v3'
TRANSFER=ROOT/'runs/transfer_v1'
ROBUST=ROOT/'runs/robust_v2'
ENCODER=ROBUST/'spatial/matched_pairs/selected.pt'
SEED=20261130


def initialize():
    RUN.mkdir(exist_ok=True)
    manifest=json.loads((TRANSFER/'manifest.json').read_text())
    assert all(v['split'] in ('train','val') for v in manifest['videos'])
    assert json.loads((ROBUST/'spatial/selection_lock.json').read_text())['selected_candidate']=='matched_pairs'
    config={'format':'recovery_v3','seed':SEED,'manifest_sha256':digest(TRANSFER/'manifest.json'),
        'source_protocol_sha256':digest(TRANSFER/'protocol.json'),'encoder_sha256':digest(ENCODER),
        'scope':['old motion where available, new motion only as fallback','fresh GRU on validation-selected matched-pair encoder'],
        'motion_default':'preserve_original_decisions','motion_comparator':'per-route validation authentic FPR target <=10% per represented domain',
        'motion_routing':'Availability only; never uses labels, dataset identity or confidence to choose a route.',
        'temporal_candidates':{'one_hz':{'interval_seconds':1.,'window':8,'minimum':3,'coverage':'all cached one-second crops'},
            'four_hz_bursts':{'interval_seconds':.25,'window':8,'minimum':3,'maximum_bursts_per_video':3,'coverage':'uniformly distributed short bursts; actual source timestamps retained'}},
        'gru_epochs':12,'gru_patience':3,'gru_lr':.001,'gru_weight_decay':.001,'fresh_optimizers':True,
        'selection':'Validation loss only; one global cutoff per GRU meets <=10% genuine validation FPR in each represented domain.',
        'evaluation':'Previously examined FF++, Celeb-DF and DFD are diagnostic replays, not fresh independent confirmation.',
        'no_new_dataset':True,'no_automatic_demo_replacement':True,'no_cross_branch_fusion':True}
    lock_config(RUN/'protocol.json',config)
    return manifest


def replay_sets():
    return {'celeb_replay':json.loads((TRANSFER/'final/manifest.json').read_text())['videos'],
        'dfd_replay':json.loads((TRANSFER/'external/protocol.json').read_text())['videos'],
        'ffpp_replay':[{**v,'domain':'FF++'} for v in json.loads((ROOT/'data/spatial/full_local_v1/manifest.json').read_text())['videos'] if v['split']=='test']}
