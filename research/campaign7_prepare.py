"""Repair calibration with complete existing identity/source groups, never tests."""
from collections import defaultdict,Counter
from .campaign7_common import ROOT,RUN,initialize,read,status
from .full_ffpp import digest,write_json

def main():
    initialize()
    if (RUN/'split_lock.json').exists():return
    m=read(ROOT/'runs/experiments_v6/manifest.json');components=defaultdict(list)
    for v in m['videos']:components[v['identity_component']].append(v)
    eligible=[]
    for name,values in components.items():
        if not all(v['partition']=='train' and v['split']=='train' for v in values):continue
        c=Counter(v['label'] for v in values if v['domain']=='Celeb-DF')
        if c[0]>=20 and c[1]>=20:eligible.append((len(values),name))
    assert eligible,'No complete training component can repair calibration under the fixed rule'
    _,chosen=max(eligible);changed=[]
    for v in m['videos']:
        v['v6_partition']=v['partition']
        if v['identity_component']==chosen:v['partition']='calibration';changed.append(v['video_id'])
    roles={v['video_id']:v['partition'] for v in m['videos']}
    for s in m['samples']:s['partition']=roles[s['video_id']]
    identity={};source={};sha={};crop={}
    for v in m['videos']:
        if v['partition']=='excluded_identity':continue
        for registry,k in [(identity,v['identity_component']),(sha,v['video_sha256'])]+[(source,(v['domain'],s)) for s in v['source_ids']]:
            assert k not in registry or registry[k]==v['partition'];registry[k]=v['partition']
        assert not(v['partition']=='train' and v['split']!='train')
    for s in m['samples']:
        if s['partition']=='excluded_identity':continue
        k=s['crop_sha256'];assert k not in crop or crop[k]==s['partition'];crop[k]=s['partition']
    cal=[v for v in m['videos'] if v['partition']=='calibration'];cal_counts=Counter((v['domain'],v['label']) for v in cal)
    assert all(cal_counts[(d,label)]>=20 for d in ('FF++','Celeb-DF') for label in (0,1))
    write_json(RUN/'manifest.json',m);write_json(RUN/'split_audit.json',{'passed':True,'counts':dict(Counter(roles.values())),
        'reserved_component':chosen,'moved_from_original_train_to_calibration':changed,'calibration_counts':{str(k):v for k,v in cal_counts.items()},
        'cross_partition_identity_components':0,'cross_partition_source_ids':0,'cross_partition_video_hashes':0,'cross_partition_exact_crop_hashes':0,
        'estimated_not_human_verified_identities':True,'parent_exposure_disclosed':True})
    write_json(RUN/'split_lock.json',{'manifest_sha256':digest(RUN/'manifest.json'),'source_sha256':digest(__file__),'protocol_sha256':digest(RUN/'protocol.json')})
    status('calibration_repaired',counts=dict(Counter(roles.values())),cdf_calibration_genuine=cal_counts[('Celeb-DF',0)],cdf_calibration_fake=cal_counts[('Celeb-DF',1)])

if __name__=='__main__':main()
