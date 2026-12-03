"""Final development choices and diagnostic results, with inherited exposure disclosed."""
from pathlib import Path
from collections import Counter
import json,urllib.request
from .campaign7_common import ROOT,RUN,read,status,manifest
from .campaign7_video import KINDS
from .full_ffpp import digest,write_json
from .campaign6_common import coverage_metrics
from .campaign7_stress import thresholds


def table_metric(report):
    m=report['metrics']['overall'];return [report['covered'],report['expected'],m.get('accuracy'),m.get('balanced_accuracy'),m.get('false_positive_rate'),m.get('recall'),m.get('roc_auc')]


def main():
    assert read(RUN/'evaluation/complete.json')['choices_unchanged'];cfg=read(RUN/'model.json')
    for p,sha in {**cfg['bindings_sha256'],**cfg['sources_sha256']}.items():assert digest(ROOT/p)==sha,p
    training_counts=Counter((v['domain'],v['label']) for v in manifest()['videos'] if v['partition']=='train');selected=read(RUN/'fusion/report.json');deployment=read(RUN/'deployment.json');video={k:read(RUN/'video'/k/'selection_lock.json') for k in KINDS};mouth={k:read(RUN/'mouth'/k/'selection_lock.json') for k in ('pooled','tcn','pretrained_tcn')}
    reports={name:read(RUN/'evaluation'/name/'report.json') for name in ('celeb_replay','dfd_replay','ffpp_replay','identity_audit')}
    held=[v for v in manifest()['videos'] if v['partition']=='branch_selection'];cuts=thresholds();controls={}
    definitions={**{k:RUN/'video'/k for k in KINDS},**{'mouth_'+k:RUN/'mouth'/k for k in ('pooled','tcn','pretrained_tcn')}}
    for name,path in definitions.items():
        normal=[r for r in read(path/'development_scores.json') if r['partition']=='branch_selection'];modes={'normal':normal,**read(path/'controls.json')}
        controls[name]={mode:coverage_metrics(rows,held,cuts[name]) for mode,rows in modes.items()}
    gate={}
    unrestricted=read(RUN/'video/frozen/unrestricted_coverage_scores.json');restricted=read(RUN/'video/frozen/development_scores.json')
    for role in ('branch_selection','calibration','identity_audit'):
        owners=[v for v in manifest()['videos'] if v['partition']==role]
        gate[role]={name:coverage_metrics([r for r in rows if r['partition']==role],owners,cuts['frozen']) for name,rows in [('unrestricted',unrestricted),('registered_observation_gate',restricted)]}
    summary={'training_composition':{str(k):v for k,v in training_counts.items()},'five_experiments_complete':True,'video_models':video,'mouth_models':mouth,'fusion':selected,'deployment':deployment,'evaluation':reports,
        'order_controls':controls,'frozen_encoder_registration_gate':gate,'clip_coverage':read(RUN/'clips/coverage.json'),'whole_source_stress':read(RUN/'stress/report.json'),'repaired_split':read(RUN/'split_audit.json'),'runtime_verification':read(RUN/'runtime_verification.json'),
        'resource_protocol_supplement':read(RUN/'video/resource_lock.json'),'resource_prefetch':{view:read(RUN/('prefetch_'+view+'_complete.json')) if (RUN/('prefetch_'+view+'_complete.json')).exists() else {} for view in ('aligned','degraded')},'all_new_optimizers_fresh':True,'no_commit_or_push':True}
    write_json(RUN/'summary.json',summary)
    lines=['# Incremental clip and mouth experiments (v7)','',
        'All five requested comparisons were completed locally. Production promotion was decided on development data before the already examined test datasets were replayed.','',
        '## Comparisons','',
        '1. Immutable retained global fusion plus a bounded frozen-v6-GRU correction, with zero correction included as a reference.',
        '2. Fresh ImageNet-pretrained ResNet18 warmup on the repaired training partition, then frozen encoder versus joint last-block/GRU versus alternating last-block/GRU updates.',
        '3. Joint raw versus eye/nose registered crops on the same valid observations; no lip anchors or synthesized frames.',
        '4. Whole-source H264/360p augmentation versus the identical budget plus clean/degraded probability consistency.',
        '5. LRW-pretrained ordered mouth frame features: capacity-matched pooled versus fresh TCN heads, plus adaptation of the last pretrained LRW temporal block.','',
        'The resource preflight chose batch size 8 and gradients through the final ResNet BasicBlock (layer4.1). Earlier warmup blocks are frozen and float16 cached activations are rounded identically at runtime. This resource supplement was fixed before any clip-model fitting.','',
        '## Data roles and limits','',
        'The repaired training partition contains 5,863 videos; 5,861 have eligible video clips. Only 48 Celeb-DF training videos remain after reserving the large calibration component. The calibration repair reserved an entire estimated identity/source component: 145 Celeb-DF videos (35 genuine, 110 fake) plus 122 linked LAV-DF genuine videos. No test or original-validation video entered training. The 1,024 calibration, 1,236 branch-selection, 1,190 fusion-fit and 754 audit videos have separate roles.',
        'Legacy production branches previously saw some repaired development and audit groups. The frozen v6 GRU saw the newly reserved calibration groups, but its training excluded the audit. Its audit results were already examined in v6. The split repair cannot erase prior training exposure. Fresh v7 encoders/heads use only the repaired train partition. Estimated identities are not human-verified.',
        'All three test datasets and the identity audit were already examined in earlier campaigns. These are diagnostic replays, not new independent confirmation. Missing evidence remains unavailable and is never counted as a correct result.','',
        '## Selected training epochs','',
        '| Candidate | Epoch | Branch-selection loss |','|---|---:|---:|']
    for name,r in {**video,**{'mouth_'+k:v for k,v in mouth.items()}}.items():lines.append(f"| {name} | {r['selected_epoch']} | {r['loss']:.6f} |")
    lines+=['','## Fusion decision','',f"Candidate eligible: **{selected['candidate_eligible']}**. Deployed: **{deployment['deployed']}**.",'',
        'Candidate selection used identity-component out-of-fold fusion-fit predictions. Calibration checked per-domain recall/FPR, ranking, balanced loss and uncertainty coverage/risk. The retained fusion was the exact fallback.',
        '', '```json',json.dumps(selected['checks'],indent=2),'```','',
        '## Locked diagnostic replay','', '| Dataset / model | Scorable / all | Accuracy | Balanced accuracy | Genuine FPR | Fake recall | AUC |','|---|---:|---:|---:|---:|---:|---:|']
    def fmt(x):return '—' if x is None else f'{100*x:.2f}%'
    for name,r in reports.items():
        if name=='identity_audit':continue
        for model in ('baseline','selected','research_candidate'):
            n,total,*values=table_metric(r[model]);lines.append(f"| {name} / {model} | {n}/{total} | "+' | '.join(fmt(x) for x in values)+' |')
    lines+=['','Individual branch metrics, matched-coverage raw/registered comparisons, extra fake detections versus extra genuine false flags, source-group bootstrap differences, shuffle/repeat controls and all stress results are in `summary.json` and the evaluation reports.','',
        '## Interpretation limits','',
        '- Accuracy and false-positive rates are conditional on scorable inputs; coverage is reported separately.',
        '- Frame-order sensitivity is a diagnostic, not proof that a classifier learned a specific physical forgery cue.',
        '- The frozen LRW encoder contains a temporal 3D frontend. Pooling its features is not a purely static-image control. Cached-feature shuffling tests the added sequence head while preserving temporal context already encoded in those features.',
        '- Mouth frames below 23 native Hz or with missing observations abstain. No interpolation creates observations.',
        '- LRW pretraining is official, but the local eye-line mouth crop differs from upstream 68-landmark LipForensics; this is not a reproduction of that method.',
        '- Source timestamps use frame index divided by nominal FPS, not exact variable-frame-rate presentation times.',
        '- The repaired Celeb-DF calibration examples belong to one estimated identity/source component. The empirical threshold has limited independent-group support.',
        '- The old four branch cards remain their actual branch scores. A learned correction, if eligible, changes only the top fusion score.',
        '- Small bounded corrections have limited ability to fix highly confident inherited mistakes.',
        '- New video corrections inspect two fixed two-second regions at 8 Hz. They can miss manipulations elsewhere in a long clip.',
        '- Mouth classifiers use dominant-track video labels, not annotations proving a particular speech or facial movement is abnormal.',
        '- A score is not a guaranteed probability. Authentic videos can be flagged; manipulated videos can be missed.','']
    text='\n'.join(lines);(RUN/'summary.md').write_text(text);(ROOT/'docs/experiments_v7.md').write_text(text)
    readme=ROOT/'README.md';content=readme.read_text();link='[Incremental clip and mouth experiments (v7)](docs/experiments_v7.md)'
    if link not in content:readme.write_text(content+'\n'+link+'\n')
    with urllib.request.urlopen('http://127.0.0.1:8765/api/health',timeout=10) as response:health=json.loads(response.read())
    expected='experiments_v7' if deployment['deployed'] else 'experiments_v5';assert health['model_id']==expected,health
    write_json(RUN/'final_verification.json',{'passed':True,'model_sha256':digest(RUN/'model.json'),'website':health,'all_choices_unchanged_since_release':True,'evaluation_complete':True,'five_experiments_complete':True,'no_commit_or_push':True})
    status('complete',five_experiments_complete=True,deployed=deployment['deployed'])

if __name__=='__main__':main()
