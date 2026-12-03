"""Seven follow-up comparisons with immutable inputs and explicit data roles."""
from collections import Counter
import hashlib,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'runs/experiments_v6/cache/matplotlib'))
import numpy as np
from .full_ffpp import digest,write_json
from .robust_common import lock_config

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/experiments_v6'
SEED=20261203
METHODS=('Deepfakes','Face2Face','FaceSwap','NeuralTextures')

def key(value):return hashlib.sha256(value.encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def status(stage,**extra):
    value={'stage':stage,**extra};write_json(RUN/'status.json',value);print(json.dumps(value),flush=True)
def manifest():return read(RUN/'manifest.json')
def initialize():
    RUN.mkdir(exist_ok=True)
    protocol={'format':'seven_comparisons_v6','seed':SEED,
        'source_manifest_sha256':digest(ROOT/'runs/improve_v4/manifest.json'),
        'baseline_sha256':digest(ROOT/'runs/experiments_v5/model.json'),
        'experiments':['fresh ImageNet ResNet18 paired natural vs landmark self-blending',
            'frozen CLIP ViT-B32 regularized linear vs nonlinear adapter',
            'matched appearance GRU vs delta-only GRU vs appearance+delta contrastive GRU',
            'local residual classifier vs existing spectral readout vs frequency removal',
            'fusion selected by fake recall at a predefined 5% genuine validation false-positive budget',
            'whole-source-video compression/resize stress before YuNet detection and tracking',
            'identity-screened partitions and four held-manipulation comparisons'],
        'identity_rule':'Local SFace embeddings on genuine crops; same source groups always united. Similarity-connected groups stay together. Unknown groups excluded from strict training. Estimated identities, not verified human labels.',
        'identity_cosine_threshold':.5,'identity_crops_per_genuine_video':3,
        'split_rule':'Never move original validation to training. Purge train groups linked to original validation; hold out 15% of remaining original-train identity components for audit only. Reassign original validation components together to selection/fusion/calibration.',
        'train_frames_per_video_per_epoch':2,'encoder_max_epochs':10,'encoder_patience':3,
        'temporal_max_epochs':16,'temporal_patience':3,'fresh_optimizers':True,
        'selection':'Branches on branch_selection; fusion hyperparameters on grouped fusion_fit OOF; calibration only for final cutoff and promotion. identity_audit is never used for choices.',
        'fpr_budget':.05,'deployment':'Candidate needs per-domain calibration FPR <=5%, BA no worse than baseline by >1pp, mean BA increase, balanced BCE reduction >=1%, coverage retention, and native runtime parity. No test-driven override.',
        'manipulation_holdout':'Four FF++ train-only-FF++ CLIP-head refits, omit one manipulation in each fit; assess omitted manipulation plus genuine selection videos. Not an independent dataset.',
        'whole_video_stress':'Stratified selection-only videos, full video re-encoded before detection. Include unavailable inputs with a neutral loss penalty. Do not calibrate on corruptions.',
        'previous_tests':'FF++, Celeb-DF and DFD were already examined. Diagnostic replay only after frozen choices; never used to train, select or recalibrate.',
        'inherited_models':'Legacy branch/fusion identity-audit scores are contaminated references; only fresh CNN/CLIP-derived heads qualify for identity-screened training claims.',
        'resources':'Bounded sampling across eligible videos; fresh encoder with only layer4/head trained. CLIP image encoder frozen; learned adapter acts on cached embeddings. No ResNet50 training.',
        'no_commit_or_push':True}
    lock_config(RUN/'protocol.json',protocol)
    return protocol

def limited(samples,n=2,epoch=0):
    from collections import defaultdict
    groups=defaultdict(list)
    for s in samples:groups[s['video_id']].append(s)
    out=[]
    for values in groups.values():
        values=sorted(values,key=lambda s:s['timestamp_seconds_estimated'])
        ids=np.unique(np.linspace(0,len(values)-1,min(n,len(values))).astype(int))
        out.extend(values[(int(i)+epoch)%len(values)] for i in ids)
    return out

def coverage_metrics(rows,videos,threshold):
    from .transfer_common import metrics
    from .robust_common import objective
    return {'metrics':metrics(rows,threshold),'loss_with_unavailable':objective(rows,videos),
        'covered':len(rows),'expected':len(videos),'unavailable':len(videos)-len(rows),
        'decision_coverage':len(rows)/max(1,len(videos))}
