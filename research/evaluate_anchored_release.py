"""Frozen anchored-model comparisons from already decoded parent records."""
import json
import time
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN as PARENT
from .anchored_fusion import predict
from .recovery_common import replay_sets
from .report_transfer import paired_interval
from .robust_common import lock_config
from .transfer_common import metrics

RUN=PARENT/'anchored/release'


def seal():
    config=json.loads((RUN/'model.json').read_text());v=json.loads((RUN/'runtime_verification.json').read_text())
    assert v['passed'] and v['model_sha256']==digest(RUN/'model.json')
    out=RUN/'evaluation';out.mkdir(exist_ok=True)
    lock_config(out/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),'weights_sha256':digest(RUN/'weights.json'),
        'runtime_verification_sha256':digest(RUN/'runtime_verification.json'),'source_sha256':digest(__file__),
        'rule':'No new fitting, threshold changes or selection from these existing test replays.'})
    return config


def main():
    config=seal();model=json.loads((RUN/'weights.json').read_text());out=RUN/'evaluation';sets=replay_sets();tables=[]
    for split in ('ffpp_replay','celeb_replay','dfd_replay'):
        videos=sets[split];destination=out/split;destination.mkdir(exist_ok=True);records=destination/'records';records.mkdir(exist_ok=True)
        remaining={v['video_sha256']:v for v in videos if not (records/(v['video_sha256']+'.json')).exists()}
        while remaining:
            progressed=False
            for sha,v in list(remaining.items()):
                source=PARENT/'evaluation'/split/'records'/(sha+'.json')
                if not source.exists():continue
                r=json.loads(source.read_text());assert r['video']==v
                row={'original_scores':r['original_scores'],'branch_scores':r['selected_scores']}
                p,n,delta,_=predict(model,[row]);value=float(p[0]) if n[0]>=2 else None
                write_json(records/(sha+'.json'),{'video':v,'score':value,'reference_score':r['current_fusion_score'],
                    'correction_logit':float(delta[0]),'source_sha256':digest(source)})
                del remaining[sha];progressed=True
            write_json(RUN/'status.json',{'stage':'diagnostic_replay','split':split,'completed':len(videos)-len(remaining),'expected':len(videos)})
            if progressed:print('Anchored release replay',split,len(videos)-len(remaining),'/',len(videos),flush=True)
            if remaining:
                status=PARENT/'status.json'
                if status.exists() and json.loads(status.read_text()).get('stage')=='failed':raise RuntimeError('Parent replay failed')
                time.sleep(10)
        values=[json.loads((records/(v['video_sha256']+'.json')).read_text()) for v in videos]
        a=[{**r['video'],'score':r['reference_score']} for r in values if r['reference_score'] is not None]
        b=[{**r['video'],'score':r['score']} for r in values if r['score'] is not None]
        before=metrics(a,model['reference']['threshold']);after=metrics(b,model['threshold'])
        write_json(destination/'report.json',{'model':after,'reference':before,'covered':len(b),'expected':len(videos),
            'paired_comparison':paired_interval(a,b,model['reference']['threshold'],model['threshold']),'independent_new_test':False})
        for name,r,count in [('anchored',after,len(b)),('previous',before,len(a))]:
            m=r['overall'];tables.append(f"{split} | {name} | {count}/{len(videos)} | accuracy={m['accuracy']*100:.2f}% BA={m['balanced_accuracy']*100:.2f}% recall={m['recall']*100:.2f}% FPR={m['false_positive_rate']*100:.2f}%")
        (RUN/'results.txt').write_text('\n'.join(tables)+'\n')
    write_json(out/'complete.json',{'state':'complete','test_changed_choices':False})


if __name__=='__main__':main()
