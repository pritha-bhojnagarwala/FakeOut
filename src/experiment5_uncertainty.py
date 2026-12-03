"""Selective assessment and bounded targeted phase-shift recheck experiment."""
import copy,json
import numpy as np
import torch
from .experiment5_common import ROOT,RUN,SEED,initialize,status,logit,sigmoid
from .experiment5_dense import extract
from .experiment5_features import make_record
from .experiment5_temporal import Temporal,scores
from .experiment5_fusion import evidence,predict
from .spatial import load_checkpoint
from .improvement_models import BranchHead
from .transfer_common import metrics
from .full_ffpp import digest,write_json
from .robust_common import lock_config


def assess(rows,cut,margin):
    p=np.asarray([r['score'] for r in rows]);y=np.asarray([r['label'] for r in rows]);decided=np.abs(logit(p)-logit(cut))>=margin
    wrong=(p>=cut)!=y
    return {'total':len(rows),'decided':int(decided.sum()),'uncertain':int((~decided).sum()),'coverage':float(decided.mean()),
        'error_rate_among_decided':float(wrong[decided].mean()) if decided.any() else None,
        'errors_over_all_inputs':float((wrong&decided).mean()),'uncertain_over_all_inputs':float((~decided).mean()),
        'note':'Abstentions are unresolved, not correct predictions. Coverage must accompany decided-case accuracy.'}


class Rechecker:
    def __init__(self,device='cpu'):
        self.device=torch.device(device);d=json.loads((RUN/'encoders/selection.json').read_text());self.encoder=load_checkpoint(ROOT/d['path'],self.device)[0]
        self.frequency=BranchHead('spectrum_cnn').to(self.device);self.frequency.load_state_dict(torch.load(ROOT/'runs/improve_v4/branches/spectrum_cnn/best.pt',map_location='cpu',weights_only=True)['state']);self.frequency.eval()
        self.temporal=Temporal().to(self.device);self.temporal.load_state_dict(torch.load(RUN/'temporal/dense/best.pt',map_location='cpu',weights_only=True)['state']);self.temporal.eval()
        self.branches=json.loads((RUN/'branch_selection.json').read_text())
    def shifted(self,row,path,offset=.5):
        # Recheck the two originally inspected regions at new phases; no whole-video rescan.
        regions=[float(t[0])+1. for t in row['times']]
        raw=extract(path,offset=offset,regions=regions or None);images=[p for p,b in raw['images']]
        arrays=make_record(self.encoder,self.frequency,images,raw,self.device)
        r={'video':{k:row[k] for k in ('video_id','label','partition','domain','group_id','manipulation_type') if k in row},
           'arrays':{'dense_'+k:v for k,v in arrays.items()},'dense_windows':raw['windows'],'dense_frames':raw['frames']}
        temp=scores(self.temporal,[r],'dense',self.device);values=temp[0]['window_scores'] if temp else []
        c=self.branches['calibrations'];local,times=evidence(r,values,c['spatial']['calibration'],c['dense']['calibration'],self.branches['frequency_calibration'])
        updated=list(row['new_scores'])
        if self.branches['temporal_kind']=='dense':
            from .select_improvement_branches import calibrated
            updated[1]=float(calibrated([temp[0]['score']],c['dense']['calibration'])[0]) if temp else None
        updated[2]=float(np.mean([v[2] for v in local])) if local else None
        return {**row,'new_scores':updated,'local':local,'times':times},raw


def main():
    initialize();out=RUN/'uncertainty';out.mkdir(exist_ok=True)
    if (out/'selection_lock.json').exists():return
    frozen=json.loads((RUN/'fusion/weights.json').read_text());candidate=json.loads((RUN/'fusion/candidate.json').read_text());rows=json.loads((RUN/'frozen_validation_scores.json').read_text())
    fit=[r for r in rows if r['partition']=='fusion_fit'];cal=[r for r in rows if r['partition']=='calibration'];cut=frozen['threshold']
    if not frozen.get('baseline_only',False):
        report=json.loads((RUN/'fusion/report.json').read_text());chosen_cv=int(np.argmin(report['cv_losses']))
        fit=json.loads((RUN/'fusion'/f'cv_{chosen_cv}.json').read_text())['oof']
        c=frozen['calibration'];fit=[{**r,'score':float(sigmoid(logit(r['score'])*c['slope']+c['bias']))} for r in fit]
    # A predeclared small margin grid; select on fusion-fit development only, then report calibration unchanged.
    margins=[0.,.15,.3,.5,.75];trials=[{'margin':m,**assess(fit,cut,m)} for m in margins]
    valid=[t for t in trials if t['coverage']>=.85]
    chosen=min(valid,key=lambda t:(t['error_rate_among_decided'],-t['coverage']))['margin']
    protocol={'source_sha256':digest(__file__),'fusion_weights_sha256':digest(RUN/'fusion/weights.json'),
        'candidate_sha256':digest(RUN/'fusion/candidate.json'),'input_scores_sha256':digest(RUN/'frozen_validation_scores.json'),
        'encoder_selection_sha256':digest(RUN/'encoders/selection.json'),'dense_temporal_sha256':digest(RUN/'temporal/dense/best.pt'),
        'margin_grid':margins,'minimum_development_coverage':.85,'recheck_sample':'96 closest branch-selection videos plus 48 group-disjoint controls; up to 96 triggered calibration videos plus 32 group-disjoint controls.',
        'maximum_automatic_rechecks':1,'phase_seconds':.5,'scope':'Only two dense inspected regions shift; original four-branch baseline stays unchanged.',
        'fallback':'A rejected fusion candidate is not promoted through rechecking.'}
    lock_config(out/'protocol.json',protocol)
    held=[r for r in rows if r['partition']=='branch_selection'];ordered=sorted(held,key=lambda r:abs(float(logit(r['score'])-logit(cut))))
    selected=ordered[:96];used={(r['domain'],r['group_id']) for r in selected}
    rest=[r for r in ordered[96:] if (r['domain'],r['group_id']) not in used]
    rng=np.random.default_rng(SEED);controls=[rest[i] for i in rng.choice(len(rest),min(48,len(rest)),replace=False)]
    cal_near=sorted([r for r in cal if abs(float(logit(r['score'])-logit(cut)))<chosen],key=lambda r:abs(float(logit(r['score'])-logit(cut))))[:96]
    used_cal={(r['domain'],r['group_id']) for r in cal_near};remaining_cal=[r for r in cal if (r['domain'],r['group_id']) not in used_cal]
    cal_controls=[remaining_cal[i] for i in rng.choice(len(remaining_cal),min(32,len(remaining_cal)),replace=False)]
    planned=[(r,True) for r in selected]+[(r,False) for r in controls]+[(r,True) for r in cal_near]+[(r,False) for r in cal_controls]
    video={v['video_id']:v for v in initialize()['videos']};torch.set_num_threads(2);rechecker=Rechecker('mps');records=[]
    cache=out/'records';cache.mkdir(exist_ok=True)
    for i,(row,is_uncertain_sample) in enumerate(planned,1):
        sha=video[row['video_id']]['video_sha256'];path=cache/(sha+'.json')
        if path.exists():records.append(json.loads(path.read_text()));continue
        shifted,raw=rechecker.shifted(row,video[row['video_id']]['video_path']);first=float(predict(candidate,[row])[0]);second=float(predict(candidate,[shifted])[0])
        combined=float(sigmoid((logit(first)+logit(second))/2)) if shifted['local'] else first
        record={'video_id':row['video_id'],'label':row['label'],'domain':row['domain'],'group_id':row['group_id'],
            'manipulation_type':row['manipulation_type'],'first_score':first,'shifted_score':second,'score':combined,
            'partition':row['partition'],'is_uncertain_sample':is_uncertain_sample,'phase_changed':shifted['times']!=row['times'],'recheck_has_evidence':bool(shifted['local'])}
        write_json(path,record);records.append(record)
        if i%12==0:status('targeted_recheck_experiment',completed=i,expected=len(planned))
    before=[{**r,'score':r['first_score']} for r in records];after=records
    report={'margin_trials':trials,'selected_logit_margin':chosen,'calibration':assess(cal,cut,chosen),
        'baseline_calibration':assess(cal,cut,0.),'targeted_recheck_first':metrics(before,candidate['threshold']),
        'targeted_recheck_combined':metrics(after,candidate['threshold']),
        'changed_scores':sum(abs(r['first_score']-r['shifted_score'])>1e-5 for r in records),'recheck_count':len(records),
        'candidate_deployable':not frozen.get('baseline_only',False),'recheck_used_to_promote_candidate':False,
        'diagnostic_limit':'The targeted sample deliberately concentrates uncertain cases, so its accuracy is not a whole-dataset estimate.'}
    # Enable recheck averaging only if the branch-selection experiment improves balanced loss.
    from .transfer_common import selection_loss
    trigger_checks={}
    for part in ('branch_selection','calibration'):
        triggered=[r for r in records if r['partition']==part and abs(float(logit(r['first_score'])-logit(cut)))<chosen]
        enough=len(triggered)>=20 and min(sum(r['label']==label for r in triggered) for label in (0,1))>=5 and len({(r['domain'],r['group_id']) for r in triggered})>=5
        first=[{**r,'score':r['first_score']} for r in triggered]
        improved=bool(enough and selection_loss(triggered)<selection_loss(first)*.99)
        trigger_checks[part]={'triggered':len(triggered),'enough_evidence':enough,'loss_improved':improved,
            'first':metrics(first,candidate['threshold']),'combined':metrics(triggered,candidate['threshold'])}
    gain=all(r['loss_improved'] for r in trigger_checks.values());report['trigger_matched_checks']=trigger_checks
    policy={'logit_margin':chosen,'maximum_rechecks':1,'phase_seconds':.5,'automatic_recheck_enabled':bool(gain and chosen>0 and not frozen.get('baseline_only',False)),
        'uncertainty_enabled':bool(report['calibration']['coverage']>=.85 and report['calibration']['error_rate_among_decided']<report['baseline_calibration']['error_rate_among_decided'])}
    write_json(out/'policy.json',policy);write_json(out/'report.json',report)
    write_json(out/'selection_lock.json',{'policy_sha256':digest(out/'policy.json'),'report_sha256':digest(out/'report.json'),'test_used':False})
    status('uncertainty_complete',policy=policy)


if __name__=='__main__':main()
