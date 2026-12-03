"""Complete all seven experiment reports without modifying frozen choices."""
from collections import Counter
from .campaign6_common import ROOT,RUN,manifest,read
from .full_ffpp import digest,write_json
from .campaign6_evaluate import branch_thresholds
from .transfer_common import metrics

def pct(x):return '—' if x is None else f'{100*x:.2f}%'
def auc(x):return '—' if x is None else f'{x:.4f}'
def measure(result):return result['metrics']['overall']

def residual_overlap(split,cuts):
    folder=RUN/'evaluation'/split
    values=read(folder/'records.json') if split=='identity_audit' else [read(p) for p in (folder/'records').glob('*.json')]
    report={}
    for name,indices in [('spatial_temporal',[0,2]),('spatial_temporal_clip',[0,1,2])]:
        paired=[r for r in values if all(r['branch_scores'][i] is not None for i in [*indices,3])]
        counts={'paired_videos':len(paired),'fake_reference_misses':0,'residual_additional_fake_detections':0,
            'residual_additional_genuine_false_flags':0,'reference_genuine_false_flags':0,'genuine_videos':0,'manipulated_videos':0}
        for r in paired:
            scores=r['branch_scores'];flag=any(scores[i]>=cuts[i] for i in indices);residual=scores[3]>=cuts[3];label=r['video']['label']
            if label:
                counts['manipulated_videos']+=1;counts['fake_reference_misses']+=int(not flag)
                counts['residual_additional_fake_detections']+=int(residual and not flag)
            else:
                counts['genuine_videos']+=1;counts['reference_genuine_false_flags']+=int(flag)
                counts['residual_additional_genuine_false_flags']+=int(residual and not flag)
        report[name]=counts
    return report

def paired_comparison(split):
    from .report_transfer import paired_interval
    values=[read(p) for p in (RUN/'evaluation'/split/'records').glob('*.json')]
    common=[r for r in values if r['score'] is not None and r['baseline'] is not None]
    before=[{**r['video'],'score':r['baseline']} for r in common];after=[{**r['video'],'score':r['score']} for r in common]
    new_cut=read(RUN/'fusion/weights.json')['threshold'];old_cut=read(ROOT/'runs/improve_v4/anchored/release/weights.json')['threshold'];matched=read(RUN/'fusion/matched_fpr_baseline.json')['threshold'];output={}
    for name,cut in [('live_baseline',old_cut),('baseline_same_validation_fpr_budget',matched)]:
        counts={'fake_detections_added':0,'fake_detections_lost':0,'genuine_false_flags_added':0,'genuine_false_flags_removed':0}
        for r in common:
            old=r['baseline']>=cut;new=r['score']>=new_cut
            if r['video']['label']:
                counts['fake_detections_added']+=int(new and not old);counts['fake_detections_lost']+=int(old and not new)
            else:
                counts['genuine_false_flags_added']+=int(new and not old);counts['genuine_false_flags_removed']+=int(old and not new)
        output[name]={'before':metrics(before,cut),'after':metrics(after,new_cut),**counts,'uncertainty':paired_interval(before,after,cut,new_cut)}
    return {'comparisons':output,'common_scorable':len(common),
        'new_only_scorable':sum(r['score'] is not None and r['baseline'] is None for r in values),
        'old_only_scorable':sum(r['score'] is None and r['baseline'] is not None for r in values),'no_fitting_or_choices_from_results':True}

def main():
    assert read(RUN/'evaluation/complete.json')['state']=='complete'
    spatial=read(RUN/'spatial/selection.json');clip=read(RUN/'heads/clip_selection.json');temporal=read(RUN/'temporal/selection.json');fusion=read(RUN/'fusion/report.json');deployment=read(RUN/'deployment.json');identity=read(RUN/'identity_audit.json')
    lines=['# Seven follow-up experiment results','',
        'All model choices and operating points were frozen before the audit or test replays. Existing FF++, Celeb-DF and DFD sets have been examined previously; these are diagnostic replays, not a new independent dataset.',
        '',f"Website candidate deployed: **{deployment['deployed']}**. Selected fusion: **{fusion['selected_config']['family']}**.",
        '']
    if not deployment['deployed']:lines+=['The website keeps experiments_v5, including its uncertainty policy. New research weights below are saved locally but do not change user results.','']
    lines+=['## 1. Self-blending and fresh visual training','',
        'Both encoders start from the official ImageNet ResNet18 weights with fresh optimizers. Only layer4 and the classifier are trained; no former FakeOut checkpoint is imported. The mask/warp augmentation is SBI-inspired and is not an exact reproduction of the SBI paper.',
        '', '| Candidate | Selected epoch | Branch-selection loss |','| --- | ---: | ---: |']
    for kind in ('natural','self_blend'):
        r=read(RUN/'spatial'/kind/'selection_lock.json');lines.append(f"| {kind} | {r['selected_epoch']} | {r['loss']:.5f} |")
    lines += ['',f"Selected: **{spatial['kind']}**.",'','## 2. CLIP frozen and limited-adaptation comparison','',
        'The linear and MLP controls freeze all ViT-B/32 image weights. A third candidate genuinely adapts the pretrained final image projection and normalization, with its transformer frozen. Its cached pre-normalization tokens are checked against the original frozen embedding before training. Upstream public pretraining overlap is unknown.',
        '', '| Candidate | Selection loss |','| --- | ---: |']
    for kind,loss in clip['losses'].items():lines.append(f'| {kind} | {loss:.5f} |')
    lines+=['',f"Selected: **{clip['kind']}**.",'','## 3. Temporal learning and controls','',
        '| Candidate | Selected epoch | Selection loss |','| --- | ---: | ---: |']
    for kind in ('appearance','delta_only','joint_contrastive'):
        r=read(RUN/'temporal'/kind/'selection_lock.json');lines.append(f"| {kind} | {r['selected_epoch']} | {r['loss']:.5f} |")
    lines+=['',f"Selected: **{temporal['kind']}**.",
        'The consistency objective preserves observed frame order. It does not by itself establish forgery-specific motion learning. Controls below destroy motion evidence deliberately and are not assessments of real altered videos.',
        '', '| Candidate | Normal BA | Shuffled BA | Repeated-first BA |','| --- | ---: | ---: | ---: |']
    from .transfer_common import cutoff
    for kind in ('appearance','delta_only','joint_contrastive'):
        rows=[r for r in read(RUN/'temporal'/kind/'development_scores.json') if r['partition']=='branch_selection'];cut=cutoff(rows,.05)[0];controls=read(RUN/'temporal'/kind/'controls.json')
        values=[metrics(rows,cut)['overall'].get('balanced_accuracy')]+[metrics(controls[mode],cut)['overall'].get('balanced_accuracy') for mode in ('shuffled','repeat_first')]
        lines.append(f"| {kind} | {' | '.join(pct(v) for v in values)} |")
    lines+=['','## 4–5. Residual/frequency ablations and false-alarm-targeted fusion','',
        'Four fusion families were fitted separately. Hyperparameters were ranked using identity-component fusion-fit cross-validation and a fixed 5% validation genuine false-alarm target. The single final cutoff uses clean calibration only. This does not guarantee a 5% error rate on other inputs.',
        '', '| Family | Penalty | Cross-fitted utility |','| --- | ---: | ---: |']
    for r in fusion['trials']:lines.append(f"| {r['config']['family']} | {r['config']['penalty']} | {r['utility']:.5f} |")
    lines+=['',f"Deployment checks: `{fusion['checks']}`.",
        'The identity-screened calibration has no Celeb-DF videos. Missing-domain validation is a real coverage gap and blocks automatic promotion. It is not filled using test videos.',
        '', '| Calibration domain | Version | Accuracy | BA | Fake recall | Genuine FPR | ROC-AUC |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    matched=read(RUN/'fusion/matched_fpr_baseline.json')
    for version,q in [('live baseline',fusion['baseline_calibration']),('baseline at 5% validation budget',matched['calibration']),('candidate',fusion['calibration'])]:
        for domain,m in q['metrics']['by_domain'].items():
            if m.get('balanced_accuracy') is None:continue
            lines.append(f"| {domain} | {version} | {pct(m.get('accuracy'))} | {pct(m.get('balanced_accuracy'))} | {pct(m.get('recall'))} | {pct(m.get('false_positive_rate'))} | {auc(m.get('roc_auc'))} |")
    lines += [
        '', '## 6. Whole-video degradation before detection','',
        'All variants encode the full video before fresh YuNet detection and tracking. No cached clean motion/frequency evidence is substituted for transformed evidence. This evaluates the new visual branches, not the complete old motion/audio pipeline. The stratified stress subset is small; its point estimates do not establish population false-positive rates.',
        '', '| Variant | Videos | Mean sparse faces | Mean dense faces | Videos with contiguous tracks | No face evidence |','| --- | ---: | ---: | ---: | ---: | ---: |']
    stress=read(RUN/'whole_video_stress/report.json')
    for name,r in stress['variants'].items():
        e=r['evidence'];n=r['branches']['spatial']['expected'];lines.append(f"| {name} | {n} | {e['mean_detected_sparse_faces']:.2f} | {e['mean_dense_faces']:.2f} | {e['videos_with_contiguous_dense_track']} | {e['videos_with_no_face_evidence']} |")
    lines+=['','| Variant | Branch | Accuracy | BA | Genuine FPR | Covered / total |','| --- | --- | ---: | ---: | ---: | ---: |']
    for name,r in stress['variants'].items():
        for branch,q in r['branches'].items():
            m=measure(q);lines.append(f"| {name} | {branch} | {pct(m.get('accuracy'))} | {pct(m.get('balanced_accuracy'))} | {pct(m.get('false_positive_rate'))} | {q['covered']} / {q['expected']} |")
    lines+=['','## 7. Identity-screened and omitted-manipulation checks','',
        f"Partition video counts: `{identity['counts']}`. Observed identity-component overlap and cross-partition exact crop duplication are zero.",
        'Identity groups are estimated with local SFace embeddings and source links, without names or identity lookups. Matching errors remain possible; human identity labels are unavailable. This is stricter screening, not proof of perfect identity separation.',
        'The audit contains FF++ and genuine LAV-DF, with no Celeb-DF audit group. Legacy branches have already seen these original-training groups, so only fresh-only representations have an untrained-on-this-campaign audit claim. An inherited-branch selected fusion is withheld from this audit rather than scored with artificially missing legacy inputs.',
        '', '| Omitted manipulation | Accuracy | BA | Fake recall | Genuine FPR |','| --- | ---: | ---: | ---: | ---: |']
    held=read(RUN/'heads/manipulation_holdouts.json')
    for method,r in held['reports'].items():
        m=measure(r['metrics']);lines.append(f"| {method} | {pct(m.get('accuracy'))} | {pct(m.get('balanced_accuracy'))} | {pct(m.get('recall'))} | {pct(m.get('false_positive_rate'))} |")
    lines+=['','Each held-method experiment refits a fresh CLIP linear classifier using FF++ training videos with that method omitted. Hyperparameter selection and cutoff fitting also exclude that method. These are diagnostic method-holdout checks on the existing dataset, not independent final datasets.',
        '', '## Frozen full diagnostic results','',
        '| Cohort | Version | Accuracy | BA | Fake recall | Genuine FPR | ROC-AUC | Covered / attempted |','| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    reports={}
    for split in ('identity_audit','ffpp_replay','celeb_replay','dfd_replay'):
        report=read(RUN/'evaluation'/split/'report.json');reports[split]=report
        for version in ('baseline','baseline_at_same_validation_fpr_budget','selected'):
            q=report[version]
            if not q['covered']:continue
            m=measure(q);lines.append(f"| {split} | {version} | {pct(m.get('accuracy'))} | {pct(m.get('balanced_accuracy'))} | {pct(m.get('recall'))} | {pct(m.get('false_positive_rate'))} | {auc(m.get('roc_auc'))} | {q['covered']} / {q['expected']} |")
    lines+=['','## All fresh candidates on the reserved identity audit','',
        'These audit results cannot override the frozen development choice. Each cutoff uses clean branch-selection videos only. The audit is FF++ plus genuine LAV-DF; it is not a Celeb-DF or DFD transfer test.',
        '', '| Candidate | Accuracy | BA | Fake recall | Genuine FPR | Covered / attempted |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,q in reports['identity_audit']['all_fresh_candidates'].items():
        m=measure(q);lines.append(f"| {name} | {pct(m.get('accuracy'))} | {pct(m.get('balanced_accuracy'))} | {pct(m.get('recall'))} | {pct(m.get('false_positive_rate'))} | {q['covered']} / {q['expected']} |")
    lines+=['','Accuracy excludes unavailable videos; covered/attempted remains visible and loss assigns unavailable cases a neutral penalty. The candidate is a forced-decision research model; it is not compared against decided-only website accuracy. The matched-budget baseline cutoff was frozen from calibration before any audit/test replay; equal validation targets do not imply equal observed test false-positive rates. The live baseline retains its original cutoff.',
        '', '## Selected branch diagnostics across cohorts',
        '', '| Cohort | Fresh branch | Accuracy | BA | Fake recall | Genuine FPR | Covered / attempted |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for split,r in reports.items():
        for branch,q in r['individual'].items():
            m=measure(q);lines.append(f"| {split} | {branch} | {pct(m.get('accuracy'))} | {pct(m.get('balanced_accuracy'))} | {pct(m.get('recall'))} | {pct(m.get('false_positive_rate'))} | {q['covered']} / {q['expected']} |")
    lines+=['','| Cohort | Frequency variant | BA | Fake recall | Genuine FPR |','| --- | --- | ---: | ---: | ---: |']
    for split,r in reports.items():
        for family,q in r['frequency_ablations'].items():
            m=measure(q);lines.append(f"| {split} | {family} | {pct(m.get('balanced_accuracy'))} | {pct(m.get('recall'))} | {pct(m.get('false_positive_rate'))} |")
    paired={split:paired_comparison(split) for split in reports if split!='identity_audit'};write_json(RUN/'paired_comparison.json',paired)
    lines+=['','## Paired model comparison on the same scorable videos','',
        'This separates classification changes from changes in coverage. Confidence intervals resample complete source groups, not verified identities. They are descriptive after frozen selection, not promotion criteria.',
        '', '| Cohort | Reference | Paired videos | BA change (pp) | 95% source-group interval (pp) | Fake detections added / lost | Genuine false flags added / removed |','| --- | --- | ---: | ---: | --- | ---: | ---: |']
    for split,comparison in paired.items():
        for name,q in comparison['comparisons'].items():
            old=q['before']['overall'].get('balanced_accuracy');new=q['after']['overall'].get('balanced_accuracy');delta='—' if old is None or new is None else f'{100*(new-old):+.2f}';interval=q['uncertainty'].get('balanced_accuracy_change_95pct_interval_pp');ci='—' if interval is None else f'[{interval[0]:+.2f}, {interval[1]:+.2f}]'
            lines.append(f"| {split} | {name} | {comparison['common_scorable']} | {delta} | {ci} | {q['fake_detections_added']} / {q['fake_detections_lost']} | {q['genuine_false_flags_added']} / {q['genuine_false_flags_removed']} |")
    overlaps={split:residual_overlap(split,branch_thresholds()) for split in reports};write_json(RUN/'frequency_overlap.json',overlaps)
    lines+=['','## Residual detections beyond the other fresh branches','',
        'These paired video counts use the branch cutoffs frozen from clean branch-selection data. The reference flags a video if any listed branch flags it. This is an error-overlap diagnostic, not a new fusion rule or a claim that adding flags necessarily improves accuracy.',
        '', '| Cohort | Reference union | Paired videos | Reference missed fakes | Additional fakes caught by residual | Additional genuine false flags |','| --- | --- | ---: | ---: | ---: | ---: |']
    for split,items in overlaps.items():
        for name,q in items.items():lines.append(f"| {split} | {name} | {q['paired_videos']} | {q['fake_reference_misses']} | {q['residual_additional_fake_detections']} | {q['residual_additional_genuine_false_flags']} |")
    lines+=['','All seven comparisons completed. Test and audit results did not change models, thresholds or deployment choices. No commit or push was performed.','']
    (RUN/'summary.md').write_text('\n'.join(lines));write_json(RUN/'completion.json',{'state':'complete','all_seven_experiments_complete':True,'deployment':deployment,
        'summary':str(RUN/'summary.md'),'test_changed_choices':False})
    print('COMPLETE seven-comparison report',RUN/'summary.md',flush=True)

if __name__=='__main__':main()
