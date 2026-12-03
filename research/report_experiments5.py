"""Describe completed experiments without changing model choices."""
import json
from pathlib import Path
from .experiment5_common import RUN,ROOT
from .full_ffpp import write_json


def read(p):return json.loads((RUN/p).read_text())
def pct(v):return '—' if v is None else f'{v*100:.2f}%'


def user_flow(split,cut):
    matrix=[[0,0,0,0],[0,0,0,0]]
    for path in (RUN/'evaluation'/split/'records').glob('*.json'):
        row=json.loads(path.read_text());score=row['score']
        column=3 if score is None else 2 if row['uncertain'] else int(score>=cut)
        matrix[row['video']['label']][column]+=1
    total=sum(map(sum,matrix));decided=matrix[0][0]+matrix[0][1]+matrix[1][0]+matrix[1][1]
    return {'true_rows':['genuine','manipulated'],'prediction_columns':['no_flag','possible_manipulation','uncertain','unavailable'],
        'counts':matrix,'total':total,'decision_coverage':decided/total if total else 0,
        'accuracy_among_decided':(matrix[0][0]+matrix[1][1])/decided if decided else None,
        'note':'Uncertain and unavailable cases remain unresolved and never count as correct.'}


def main():
    encoder=read('encoders/selection.json');branches=read('branch_selection.json');fusion=read('fusion/report.json')
    uncertainty=read('uncertainty/report.json');policy=read('uncertainty/policy.json');deployment=read('deployment.json')
    stress=read('stress/report.json');lines=['# Five experiment results','',
        'All fitting and choices used the existing development source groups. Test replays below are previously examined diagnostics, not new independent confirmation.',
        '',f"Final encoder: **{encoder['selected']}**. Selected temporal candidate: **{branches['temporal_kind']}**.",
        f"Window fusion passed deployment checks: **{fusion['candidate_eligible']}**. Website update deployed: **{deployment['deployed']}**.",
        '', '## Encoder adaptation and corruption robustness','',
        '| Encoder | Best epoch | Clean/stress selection objective |','| --- | ---: | ---: |']
    if not fusion['candidate_eligible']:
        lines[7:7]=['','The live branch models and fusion weights are unchanged. The trained encoder, GRUs and window fusion below are research candidates. Only the validated uncertainty policy is added when deployment is enabled.','']
    for name in ('parent','adapted','corruption'):
        epoch='existing' if name=='parent' else str(read('encoders/'+name+'/selection_lock.json')['selected_epoch'])
        lines.append(f"| {name} | {epoch} | {stress['combined_losses'][name]:.5f} |")
    lines+=['','The objective combines full clean development loss and worst crop-stress loss. Stress includes JPEG45, resize/blur and actual H264 CRF35 face-crop encoding. This is not a whole-video-before-detection robustness test.',
        '', '## Matched temporal comparison','', '| Candidate | Selection loss | Covered videos |','| --- | ---: | ---: |']
    for name in ('sparse','dense'):
        r=branches['branch_comparison'][name];lines.append(f"| {name} | {r['selection_loss']:.5f} | {r['covered']} |")
    lines+=['','Dense uses two short 8-Hz regions; sparse uses eight-observation 1-Hz windows. Both use the selected encoder, source groups and GRU capacity. Exposure and duration coverage differ, so this is not a claim that sampling rate alone caused any change.',
        '', '## Fusion and uncertainty','',f"Fusion candidate: `{fusion['selected']}`.",
        f"Validation checks: `{fusion['checks']}`.",
        f"Automatic targeted recheck enabled: **{policy['automatic_recheck_enabled']}**. Uncertain outcome enabled: **{policy['uncertainty_enabled']}**.",
        f"Targeted development rechecks: {uncertainty['recheck_count']}; scores changed in {uncertainty['changed_scores']} cases.",
        'The recheck sample concentrates difficult cases and is not a whole-dataset accuracy estimate. A rejected fusion is never promoted by recheck results.',
        '', '## Frozen diagnostic comparisons','',
        '| Dataset | Model | Accuracy | Balanced accuracy | Fake recall | Genuine FPR |','| --- | --- | ---: | ---: | ---: | ---: |']
    reports={}
    for split in ('ffpp_replay','celeb_replay','dfd_replay'):
        r=read('evaluation/'+split+'/report.json');reports[split]=r
        for name,key in [('current baseline','baseline'),('selected / forced decision','forced_decision_candidate'),('window fusion experiment','experimental_fusion_not_used_for_selection')]:
            q=r[key]['overall'];lines.append(f"| {split} | {name} | {pct(q.get('accuracy'))} | {pct(q.get('balanced_accuracy'))} | {pct(q.get('recall'))} | {pct(q.get('false_positive_rate'))} |")
    lines+=['','Forced-decision metrics keep all scorable inputs. The uncertainty policy does not get credit for unresolved cases.',
        '', '| Dataset | Scorable / total | Decided | Uncertain | Decided-case accuracy |','| --- | ---: | ---: | ---: | ---: |']
    for split,r in reports.items():
        lines.append(f"| {split} | {r['scorable']} / {r['expected']} | {r['decided']} | {r['uncertain']} | {pct(r['selective_decided']['overall'].get('accuracy'))} |")
    flows={split:user_flow(split,read('fusion/weights.json')['threshold']) for split in reports}
    write_json(RUN/'user_flow.json',flows)
    lines+=['','## Actual website outcomes','',
        '| Dataset | Actual label | No flag | Possible manipulation | Uncertain | Unavailable |','| --- | --- | ---: | ---: | ---: | ---: |']
    for split,flow in flows.items():
        for label,values in zip(flow['true_rows'],flow['counts'],strict=True):
            lines.append(f"| {split} | {label} | {' | '.join(map(str,values))} |")
    lines+=['','This table keeps every input visible. An unresolved genuine video is not a false manipulation flag, and an unresolved manipulated video is not a successful detection.']
    lines+=['','## Individual branch diagnostics','',
        '| Dataset | Branch | Version | Balanced accuracy | Genuine FPR | Scorable |','| --- | --- | --- | ---: | ---: | ---: |']
    for split,r in reports.items():
        for branch in ('spatial','temporal','frequency'):
            for name,key in [('previous','individual_reference'),('new candidate','individual_candidates')]:
                if key not in r:continue
                q=r[key][branch]['overall'];lines.append(f"| {split} | {branch} | {name} | {pct(q.get('balanced_accuracy'))} | {pct(q.get('false_positive_rate'))} | {q['count']} |")
    lines+=['','These candidate branch diagnostics are reported even when fusion fails deployment checks. They never change the selected model after testing. The frequency candidate reuses the learned spectral CNN at dense face windows; it is not a newly trained frequency encoder.',
        '', '## Dense versus sparse temporal diagnostics','',
        '| Dataset | Sampling | Balanced accuracy | Fake recall | Genuine FPR |','| --- | --- | ---: | ---: | ---: |']
    for split,r in reports.items():
        for kind,m in r.get('matched_temporal_variants',{}).items():
            q=m['overall'];lines.append(f"| {split} | {kind} | {pct(q.get('balanced_accuracy'))} | {pct(q.get('recall'))} | {pct(q.get('false_positive_rate'))} |")
    lines+=['','## Temporal sensitivity controls','',
        '| Dataset | Model | Normal BA | Shuffled BA | Repeated-first BA |','| --- | --- | ---: | ---: | ---: |']
    for split,r in reports.items():
        for kind,c in r.get('temporal_controls',{}).items():
            normal=r['matched_temporal_variants'][kind]['overall'].get('balanced_accuracy')
            lines.append(f"| {split} | {kind} | {pct(normal)} | {pct(c['shuffled']['overall'].get('balanced_accuracy'))} | {pct(c['repeat_first']['overall'].get('balanced_accuracy'))} |")
    lines+=['','These are synthetic feature controls, not real-video assessments. Similar performance after destroying frame order suggests reliance on static features; a drop alone does not prove that the model learned manipulation-specific movement.']
    lines+=['','Decided-case accuracy must be read with its coverage and the unresolved count. Parent models already used these development groups; source separation does not establish identity separation.',
        '', 'The current model was retained whenever an experiment failed its held-development checks. No test metric changed calibration, selection or deployment. Original model files were preserved. No commit or push was performed.','']
    (RUN/'summary.md').write_text('\n'.join(lines))
    write_json(RUN/'completion.json',{'state':'complete','all_five_experiments_complete':True,'encoder':encoder['selected'],
        'temporal':branches['temporal_kind'],'fusion_eligible':fusion['candidate_eligible'],'deployment':deployment,
        'summary':str(RUN/'summary.md'),'test_changed_choices':False})
    print('COMPLETE five experiment report',RUN/'summary.md',flush=True)


if __name__=='__main__':main()
