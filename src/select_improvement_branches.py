"""Pick or retain each branch on its dedicated source-group selection split."""
import json
from pathlib import Path
import numpy as np
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN,SEED,initialize,status
from .train_fusion import development,calibrate,threshold
from .transfer_common import metrics
from .robust_common import objective


def calibrated(value,calibration):
    p=np.clip(np.asarray(value,dtype='float64'),.0001,.9999)
    z=np.log(p/(1-p))*calibration['slope']+calibration['bias']
    return 1/(1+np.exp(-np.clip(z,-50,50)))


def main():
    manifest=initialize();out=RUN/'selection';out.mkdir(exist_ok=True)
    if (out/'branches.json').exists():return
    videos=[v for v in manifest['videos'] if v['partition']!='train'];by_id={v['video_id']:v for v in videos}
    original={r['video_id']:r for r in development()}
    choices={};trial_reports={};combined={v['video_id']:{**v,'branch_scores':[],'original_scores':original[v['video_id']]['branch_scores'],'window_summaries':[]} for v in videos}
    definitions={'spatial':['linear_anchor','small_mlp'],'temporal':['gru','delta_gru'],'frequency':['spectrum_cnn'],'motion':[]}
    motion=json.loads((RUN/'motion/complete.json').read_text())
    definitions['motion']=[t['name'] for t in motion['trials']]
    for branch_index,(branch,names) in enumerate(definitions.items()):
        base=[{**v,'score':original[v['video_id']]['branch_scores'][branch_index]} for v in videos if original[v['video_id']]['branch_scores'][branch_index] is not None]
        candidates={'current':({'family':'current','branch':branch},base)}
        for name in names:
            if branch=='motion':
                rows=json.loads((RUN/'motion'/(name+'_validation_scores.json')).read_text())
                descriptor={'family':'motion_partial','name':name,'path':str((RUN/'motion'/(name+'.joblib')).relative_to(ROOT)),
                            'source_motion_model':'runs/transfer_v1/motion/model.json',
                            'source_motion_sha256':digest(ROOT/'runs/transfer_v1/motion/model.json')}
            else:
                rows=json.loads((RUN/'branches'/name/'validation_scores.json').read_text())
                descriptor={'family':'head','kind':name,'path':str((RUN/'branches'/name/'best.pt').relative_to(ROOT))}
            candidates[name]=(descriptor,rows)
        trials={};fitted={}
        selection_videos=[v for v in videos if v['partition']=='branch_selection']
        for name,(descriptor,rows) in candidates.items():
            held=[r for r in rows if r['partition']=='branch_selection'];raw=np.asarray([r['score'] for r in held]);p=np.clip(raw,.0001,.9999)
            calibration=calibrate(np.log(p/(1-p)),held)
            transformed=[{**r,'score':float(s)} for r,s in zip(rows,calibrated([r['score'] for r in rows],calibration),strict=True)]
            held=[r for r in transformed if r['partition']=='branch_selection'];cut=threshold(held)
            report={'selection_loss':objective(held,selection_videos),'metrics':metrics(held,cut),'covered':len(held),'expected':len(selection_videos)}
            trials[name]=report;fitted[name]=({**descriptor,'calibration':calibration,'threshold':cut},transformed)
        baseline=trials['current'];eligible=['current']
        for name,r in trials.items():
            if name=='current':continue
            comparisons=[]
            for domain in ('FF++','Celeb-DF'):
                before=baseline['metrics']['by_domain'].get(domain,{}).get('balanced_accuracy')
                after=r['metrics']['by_domain'].get(domain,{}).get('balanced_accuracy')
                comparisons.append(before is not None and after is not None and after>=before-.02)
            if all(comparisons) and r['covered']>=baseline['covered']*.99 and r['selection_loss']<baseline['selection_loss']*.99:eligible.append(name)
        selected=min(eligible,key=lambda n:trials[n]['selection_loss'])
        descriptor,rows=fitted[selected];descriptor['selected_candidate']=selected
        if descriptor.get('path'):descriptor['weights_sha256']=digest(ROOT/descriptor['path'])
        choices[branch]=descriptor;trial_reports[branch]={'selected':selected,'eligible':eligible,'trials':trials,
            'descriptors':{name:packet[0] for name,packet in fitted.items()}}
        lookup={r['video_id']:r for r in rows}
        for v in videos:
            row=lookup.get(v['video_id']);target=combined[v['video_id']]
            target['branch_scores'].append(row['score'] if row else None)
            summary=row.get('window_summary',[0.,0.,0.]) if row else [0.,0.,0.]
            target['window_summaries'].extend(summary if branch!='motion' else [])
        print('Selected improvement branch',branch,selected,'loss',trials[selected]['selection_loss'],'baseline',baseline['selection_loss'],flush=True)
    write_json(out/'branch_trials.json',trial_reports)
    write_json(out/'development_scores.json',list(combined.values()))
    write_json(out/'branches.json',{'branches':choices,'protocol_sha256':digest(RUN/'protocol.json'),
        'development_scores_sha256':digest(out/'development_scores.json'),'trial_report_sha256':digest(out/'branch_trials.json'),
        'rule':'New branch requires >=1% lower selection BCE, FF++ and Celeb-DF BA retained within 2pp, and >=99% baseline coverage.'})


if __name__=='__main__':main()
