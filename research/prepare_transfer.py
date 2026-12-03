"""Lock previously unexamined Celeb-DF source components for domain adaptation."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import zipfile

import cv2

from .full_ffpp import digest, write_json
from .extract_motion_upgrade import digest_text, extract_job
from .train_frequency_fft import extract as frequency_extract
from .video_utils import process_video, create_yunet_detector, DEFAULT_YUNET_MODEL

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/transfer_v1'


def source_keys(name):
    ids=re.findall(r'id\d+',name)
    seq=Path(name).stem.rsplit('_',1)[-1]
    return [i+'_'+seq for i in ids]


def protocol():
    OUT.mkdir(exist_ok=True)
    exclusions=set();prior_files=set()
    for name in ('Celeb-DF.zip','Celeb-DF-v2.zip'):
        with zipfile.ZipFile(ROOT/name) as z:
            for line in z.read('List_of_testing_videos.txt').decode().splitlines():
                if line.strip():
                    member=line.split()[1];prior_files.add(member);exclusions.update(source_keys(member))
    with zipfile.ZipFile(ROOT/'Celeb-DF-v2.zip') as z:
        members=[n for n in z.namelist() if n.startswith(('Celeb-real/','Celeb-synthesis/')) and n.endswith('.mp4')]
        eligible=[n for n in members if not set(source_keys(n))&exclusions and n not in prior_files]
        parent={}
        def find(x):
            parent.setdefault(x,x)
            if parent[x]!=x:parent[x]=find(parent[x])
            return parent[x]
        for n in eligible:
            keys=source_keys(n)
            for key in keys:parent[find(key)]=find(keys[0])
        components=defaultdict(list)
        for key in parent:components[find(key)].append(key)
        canonical={k:'celeb_source_'+','.join(sorted(v)) for v in components.values() for k in v}
        groups=sorted(components);random.Random(20261126).shuffle(groups)
        size=max(1,len(groups)//5)
        split={g:'test' if i<size else 'val' if i<2*size else 'train' for i,g in enumerate(groups)}
        videos=[]
        for n in eligible:
            keys=source_keys(n);info=z.getinfo(n)
            videos.append({'video_id':'celebv2:'+n,'member':n,'domain':'Celeb-DF',
                'split':split[find(keys[0])],'group_id':canonical[keys[0]],
                'source_ids':['celeb:'+k for k in keys],'label':int(n.startswith('Celeb-synthesis/')),
                'manipulation_type':'Celeb-DF' if n.startswith('Celeb-synthesis/') else 'youtube',
                'compression':'external','archive_crc':info.CRC,'archive_size':info.file_size,
                'video_path':str(ROOT/'data/transfer_v1/raw'/n)})
    counts=Counter((v['split'],v['label']) for v in videos)
    assert counts=={('train',0):140,('train',1):403,('val',0):43,('val',1):140,('test',0):32,('test',1):68}
    value={'seed':20261126,'source_group_rule':'Conservative connected components of BOTH filename identity/sequence keys; no assumption about which ID supplies the original clip.',
        'limitations':['Source clips are disjoint; celebrity identities can recur across groups.',
            'Adapting to Celeb-DF and testing new Celeb-DF source groups does not prove transfer to an unseen third dataset.'],
        'previously_examined_source_keys':sorted(exclusions),'prior_official_test_members':sorted(prior_files),
        'archive_sha256':digest(ROOT/'Celeb-DF-v2.zip'),'videos':videos}
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==value,'Transfer protocol changed'
    else:write_json(path,value)
    return value


def prepare_face(video):
    cv2.setNumThreads(1)
    directory=OUT/'faces'/digest_text(video['video_id'])
    path=directory/'record.json'
    if path.exists():
        result=json.loads(path.read_text());assert result['video']['video_sha256']==digest(video['video_path'])
        return result
    # process_video rejects partial folders: recover only this run's unfinished work.
    if directory.exists():
        import shutil
        shutil.rmtree(directory)
    process_video(video['video_path'],directory,create_yunet_detector(score_threshold=.85),1.,DEFAULT_YUNET_MODEL,640)
    info=json.loads((directory/'manifest.json').read_text());samples=[]
    for frame in info['frames']:
        boxes=[d for d in frame['detections'] if d['crop_status']=='saved']
        primary=max(boxes,key=lambda d:d['crop_bbox_xywh'][2]*d['crop_bbox_xywh'][3],default=None)
        if primary:
            crop=directory/primary['crop_path']
            samples.append({**{k:video[k] for k in ('video_id','group_id','label','split')},
                'frame_index':frame['frame_index'],'timestamp_seconds_estimated':frame['timestamp_seconds_estimated'],
                'crop_path':str(crop),'crop_sha256':digest(crop)})
    result={'video':{**video,'selected_primary_crops':len(samples),'preprocessing_manifest':str(directory/'manifest.json')},'samples':samples}
    write_json(path,result);return result


def main():
    p=protocol();print('Transfer source protocol locked:',dict(Counter((v['split'],v['label']) for v in p['videos'])),flush=True)
    if (OUT/'manifest.json').exists():
        from .spatial_data import validate_manifest
        existing=json.loads((OUT/'manifest.json').read_text())
        assert existing['protocol_sha256']==digest(OUT/'protocol.json')
        validate_manifest(existing)
        print('Preserving the completed transfer manifest and crop order.',flush=True)
        return
    videos=[]
    with zipfile.ZipFile(ROOT/'Celeb-DF-v2.zip') as z:
        for v in p['videos']:
            if v['split']=='test':continue  # Do not prepare or score the sealed holdout.
            path=Path(v['video_path']);path.parent.mkdir(parents=True,exist_ok=True)
            content=z.read(v['member'])
            if path.exists():assert path.read_bytes()==content
            else:path.write_bytes(content)
            videos.append({**v,'video_sha256':digest(path)})
    # Preserve the existing additional-genuine sample and official LAV-DF splits.
    old=json.loads((ROOT/'runs/motion_upgrade_v1/inventory.json').read_text())
    for v in old:
        if v.get('domain')=='LAV-DF':videos.append({**v,'split':'val' if v['split']=='external_val' else 'train'})
    prepared=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        tasks={pool.submit(prepare_face,v):v for v in videos}
        for f in as_completed(tasks):
            prepared.append(f.result())
            if len(prepared)%50==0:
                write_json(OUT/'status.json',{'state':'preparing_faces','completed':len(prepared),'expected':len(videos)})
                print('Transfer face preparation',len(prepared),'/',len(videos),flush=True)
    old=json.loads((ROOT/'data/spatial/full_local_v1/manifest.json').read_text())
    by_id={v['video_id']:v for v in old['videos'] if v['split'] in ('train','val')}
    merged_videos=[{**v,'domain':'FF++','preprocessing_manifest':str(ROOT/'data/spatial/full_local_v1'/v['preprocessing_manifest'])} for v in by_id.values()]
    merged_samples=[{**s,'crop_path':str(ROOT/'data/spatial/full_local_v1'/s['crop_path'])} for s in old['samples'] if s['video_id'] in by_id]
    for r in prepared:merged_videos.append(r['video']);merged_samples.extend(r['samples'])
    merged_videos.sort(key=lambda v:v['video_id'])
    merged_samples.sort(key=lambda s:(s['video_id'],s['frame_index'],s['crop_path']))
    from .spatial_data import validate_manifest
    manifest={'schema_version':1,'interval_seconds':1.,'videos':merged_videos,'samples':merged_samples,
        'protocol_sha256':digest(OUT/'protocol.json'),'face_selection':'Largest valid face per one-second sample; target assumptions preserved.'}
    validate_manifest(manifest)
    write_json(OUT/'manifest.json',manifest)
    print('COMPLETE transfer preparation; sealed test not extracted.',flush=True)
    write_json(OUT/'status.json',{'state':'faces_complete','completed':len(videos),'expected':len(videos),'test_accessed':False})


if __name__=='__main__':main()
