"""Screen likely repeated identities without resolving or naming any person."""
from collections import defaultdict,Counter
import json
import cv2
import numpy as np
from .campaign6_common import ROOT,RUN,SEED,key,read,initialize,status,limited
from .full_ffpp import digest,write_json

class Union:
    def __init__(self,items):self.parent={x:x for x in items}
    def find(self,x):
        while self.parent[x]!=x:self.parent[x]=self.parent[self.parent[x]];x=self.parent[x]
        return x
    def join(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)

def main():
    protocol=initialize()
    if (RUN/'identity_complete.json').exists():return
    original=read(ROOT/'runs/improve_v4/manifest.json');videos={v['video_id']:v for v in original['videos']}
    samples=defaultdict(list)
    for s in original['samples']:samples[s['video_id']].append(s)
    groups={v['domain']+':'+v['group_id'] for v in videos.values()};union=Union(groups)
    out=RUN/'identity';out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    detector=cv2.FaceDetectorYN.create(str(ROOT/'models/face_detection_yunet_2026may.onnx'),'',(224,224),.85,.3,5000)
    recognizer=cv2.FaceRecognizerSF.create(str(RUN/'assets/sface.onnx'),'')
    # One compression version per genuine source; keep three different timestamps.
    genuine={}
    for v in sorted(videos.values(),key=lambda x:(x['compression'],x['video_id'])):
        if v['label']==0:genuine.setdefault((v['domain'],tuple(v['source_ids'])),v)
    templates=[]
    for i,v in enumerate(genuine.values(),1):
        p=out/(key(v['video_id'])+'.json')
        if p.exists():r=read(p)
        else:
            features=[];used=[]
            for s in limited(samples[v['video_id']],3):
                assert digest(s['crop_path'])==s['crop_sha256']
                image=cv2.imread(s['crop_path']);detector.setInputSize((image.shape[1],image.shape[0]));_,faces=detector.detect(image)
                if faces is None:continue
                face=max(faces,key=lambda x:float(x[2]*x[3]));aligned=recognizer.alignCrop(image,face)
                x=recognizer.feature(aligned).flatten();x=x/max(float(np.linalg.norm(x)),1e-8);features.append(x);used.append(s['crop_sha256'])
            vector=np.mean(features,axis=0) if features else np.zeros(128,dtype='float32')
            vector=vector/max(float(np.linalg.norm(vector)),1e-8)
            r={'video_id':v['video_id'],'source_group':v['domain']+':'+v['group_id'],
               'vector':vector.tolist(),'observations':len(features),'crops_sha256':used}
            write_json(p,r)
        if r['observations']>=2:templates.append(r)
        if i%50==0:status('identity_screening',completed=i,expected=len(genuine))
    x=np.asarray([r['vector'] for r in templates],dtype='float32');edges=[]
    for start in range(0,len(x),128):
        similarities=x[start:start+128]@x.T
        for a,b in zip(*np.where(similarities>=protocol['identity_cosine_threshold'])):
            a+=start
            if b<=a:continue
            ga,gb=templates[a]['source_group'],templates[b]['source_group']
            if ga==gb:continue
            union.join(ga,gb);edges.append({'left':templates[a]['video_id'],'right':templates[b]['video_id'],'cosine':float(similarities[a-start,b])})
    known={r['source_group'] for r in templates}
    components=defaultdict(list)
    for v in videos.values():components[union.find(v['domain']+':'+v['group_id'])].append(v)
    roles={};purged=[]
    for component,items in components.items():
        has_val=any(v['split']=='val' for v in items)
        is_known=all(v['domain']+':'+v['group_id'] in known for v in items)
        bucket=int(key(str(SEED)+component)[:8],16)%100
        val_role='branch_selection' if bucket<40 else 'fusion_fit' if bucket<80 else 'calibration'
        for v in items:
            if v['split']=='val':role=val_role
            elif has_val or not is_known:role='excluded_identity';purged.append(v['video_id'])
            else:role='identity_audit' if bucket<15 else 'train'
            roles[v['video_id']]={**v,'legacy_partition':v['partition'],'partition':role,'identity_component':component,'identity_screened':is_known}
    selected=list(roles.values());m={'videos':selected,'samples':[{**s,'partition':roles[s['video_id']]['partition']} for s in original['samples']]}
    registry={}
    for v in selected:
        if v['partition']=='excluded_identity':continue
        c=v['identity_component'];assert c not in registry or registry[c]==v['partition'];registry[c]=v['partition']
        assert not(v['partition']=='train' and v['split']!='train')
    counts=Counter(v['partition'] for v in selected)
    assert counts['train']>2000 and all(counts[p]>100 for p in ('branch_selection','fusion_fit','calibration','identity_audit')),counts
    write_json(RUN/'manifest.json',m)
    write_json(RUN/'identity_audit.json',{'counts':dict(counts),'identity_components':len(components),'genuine_sources':len(genuine),
        'sources_with_at_least_two_observations':len(templates),'linked_edges':edges,'purged_from_training':purged,
        'observed_component_overlap':0,'human_verified_identity_labels':False,'threshold':protocol['identity_cosine_threshold'],
        'limitations':['Embedding errors can split one person or merge different people. This is screening, not a guarantee of perfect identity separation.',
        'Only genuine representatives are clustered; source relationships propagate to related manipulated videos. No identity names or lookups.']})
    write_json(RUN/'identity_complete.json',{'manifest_sha256':digest(RUN/'manifest.json'),'source_sha256':digest(__file__)})
    status('identity_screening_complete',counts=dict(counts),components=len(components))

if __name__=='__main__':main()
