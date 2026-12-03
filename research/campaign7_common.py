"""Controlled incremental video experiments; preserve the current production scorer."""
from collections import Counter
import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/experiments_v7'
os.environ.setdefault('MPLCONFIGDIR',str(RUN/'cache/matplotlib'))
os.environ.setdefault('OPENCV_FFMPEG_THREADS','1')
import numpy as np
from .full_ffpp import digest,write_json
from .robust_common import lock_config
SEED=20261204
BASE=ROOT/'runs/experiments_v5/model.json'
IMAGENET=ROOT/'runs/experiments_v6/assets/imagenet_resnet18.pth'

def read(p):return json.loads(Path(p).read_text())
def key(x):return hashlib.sha256(x.encode()).hexdigest()
def status(stage,**kw):write_json(RUN/'status.json',{'stage':stage,**kw});print(stage,json.dumps(kw),flush=True)
def manifest():return read(RUN/'manifest.json')
def old_video(video):
    # The cached pixels must match their original extraction provenance exactly.
    return next(v for v in read(ROOT/'runs/improve_v4/manifest.json')['videos'] if v['video_id']==video['video_id'])
def initialize():
    RUN.mkdir(exist_ok=True)
    protocol={'format':'incremental_video_v7','seed':SEED,'baseline_sha256':digest(BASE),
        'source_manifest_sha256':digest(ROOT/'runs/experiments_v6/manifest.json'),
        'experiments':['frozen live fusion plus bounded latest v6 joint-GRU correction',
            'fresh ImageNet CNN/GRU frozen-encoder control versus end-to-end last-block training',
            'unaligned versus five-landmark registered clips on matched valid observations',
            'clean versus whole-video degraded augmentation versus paired probability consistency',
            'LRW-pretrained ordered mouth features: pooled head versus new sequence TCN'],
        'calibration_repair':'Reserve the largest eligible original-training Celeb-DF identity/source component containing >=20 genuine and >=20 fake videos; no original test or validation video enters training.',
        'fresh_models':'Fresh ImageNet warmup and new optimizers; no downstream FakeOut weights for newly trained video encoders. v6 joint GRU is a frozen legacy-reference experiment only.',
        'legacy_exposure':'The current baseline and v6 joint GRU have prior exposure to reused development groups. The repaired partition is clean for new fitting, not a new blind evaluation of inherited models.',
        'warmup':{'epochs':8,'patience':2,'frames_per_video':2,'selection_frames':4},
        'video':{'epochs':8,'patience':3,'batch_windows':4,'frames':16,'fps':8,'windows_per_video':2,'training_windows_per_video_per_epoch':1,'trainable_encoder':'layer4 only; BatchNorm statistics frozen'},
        'alignment':'Similarity transform from two eyes and nose only; no lip-based warp, frontalization or interpolation. Matched-frame controls and full coverage are reported.',
        'degradation':'Full training source video downscaled to 360p and H264 CRF32 before YuNet detection. Temporary encoded video removed after verified paired crops are saved. Validation/test never used for this training augmentation.',
        'consistency':'Same architecture/optimization budget for augmented and consistency arms; supervised clean/degraded BCE plus 0.1 symmetric Bernoulli KL on matched valid windows.',
        'mouth':{'pretraining':'Existing official LRW weights only; no FF++ detector weights','frames':29,'minimum_hz':23,'maximum_clips_per_video':3,'epochs':16,'patience':3},
        'fusion':'Current score is an immutable logit offset. Corrections bounded to 0.5 or 1 logit, with exact zero fallback when extra evidence is missing. Candidate choice by identity-group fusion-fit CV only; include zero-correction reference.',
        'promotion':'Same global baseline cutoff initially; any calibration threshold must retain per-domain recall within 1pp and FPR within 1pp of baseline, retain ranking within 0.5pp, improve mean domain BA and reduce balanced BCE >=1%. Native parity and coverage retained. Missing FF++/CDF classes block promotion.',
        'data_roles':'train fits branches; branch_selection selects epochs/branches; fusion_fit selects/fits corrections; calibration chooses operating point and eligibility; identity_audit is diagnostic only.',
        'evaluation':'Previously examined FF++, Celeb-DF and DFD are frozen diagnostic replays after all choices. No test-driven threshold, model or deployment changes.',
        'no_resnet50':True,'no_commit_or_push':True}
    lock_config(RUN/'protocol.json',protocol);return protocol

def limited(samples,n=2,epoch=0):
    from collections import defaultdict
    groups=defaultdict(list)
    for s in samples:groups[s['video_id']].append(s)
    out=[]
    for values in groups.values():
        values=sorted(values,key=lambda s:s['timestamp_seconds_estimated']);ids=np.unique(np.linspace(0,len(values)-1,min(n,len(values))).astype(int))
        out.extend(values[(int(i)+epoch)%len(values)] for i in ids)
    return out

def describe(rows,videos,threshold):
    from .transfer_common import metrics
    from .robust_common import objective
    return {'metrics':metrics(rows,threshold),'loss':objective(rows,videos),'covered':len(rows),'expected':len(videos)}
