"""Reserve a labelled external video archive and compare frozen branch models."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import shutil
import time
import zipfile

from .evaluate_transfer import model_files,summarize_records
from .full_ffpp import digest,write_json
from .predict_transfer_pair import PairPredictor

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/transfer_v1';OUT=RUN/'external'
PAIR=None


def folder_label(name):
    tokens={re.sub(r'[\s-]+','_',s.lower()) for s in PurePosixPath(name).parts[:-1]}
    real=bool(tokens&{'real','reals','original','originals','original_sequences','original_videos','real_videos','dfd_original_sequences','actors'})
    fake=bool(tokens&{'fake','fakes','manipulated','manipulated_sequences','manipulated_videos','fake_videos','deepfake_videos','deepfakedetection','dfd_manipulated_sequences'})
    if real and fake:raise ValueError('Conflicting label folders: '+name)
    return 0 if real else 1 if fake else None


def metadata_labels(z):
    labels={};groups={}
    for info in z.infolist():
        if PurePosixPath(info.filename).name.lower().startswith('metadata') and info.filename.endswith('.json') and info.file_size<20*1024**2:
            value=json.loads(z.read(info));prefix=PurePosixPath(info.filename).parent
            entries=value.items() if isinstance(value,dict) else [(r.get('file',r.get('filename','')),r) for r in value if isinstance(r,dict)] if isinstance(value,list) else []
            for name,row in entries:
                if not isinstance(row,dict):continue
                label=str(row.get('label','')).upper()
                if label not in ('REAL','FAKE'):continue  # Never guess numeric label conventions.
                member=str(prefix/name);labels[member]=int(label=='FAKE')
                original=row.get('original');groups[member]=str(prefix/original) if original else member
    return labels,groups


def dfd_source_groups(members):
    """Conservatively connect both possible actor/scene originals, not identities."""
    parent={};keys={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    for member in members:
        parts=PurePosixPath(member).stem.split('__')
        if len(parts)<2 or not re.fullmatch(r'\d{2}(?:_\d{2})?',parts[0]):continue
        values=[actor+'__'+parts[1] for actor in parts[0].split('_')];keys[member]=values
        for v in values:parent[find(v)]=find(values[0])
    components={}
    for key in parent:components.setdefault(find(key),[]).append(key)
    canonical={key:'dfd_source_'+hashlib.sha256(','.join(sorted(values)).encode()).hexdigest() for values in components.values() for key in values}
    return {member:canonical[values[0]] for member,values in keys.items()}


def known_hashes():
    paths=[ROOT/'data/spatial/full_local_v1/manifest.json',RUN/'manifest.json',RUN/'final/manifest.json',
        ROOT/'runs/celeb_df_v1_frozen_v1/manifest.json',ROOT/'runs/celeb_df_v2_frozen_v1/manifest.json']
    hashes=set()
    for path in paths:
        for v in json.loads(path.read_text())['videos']:hashes.add(v['video_sha256'])
    return hashes


def prepare(archive):
    OUT.mkdir(exist_ok=True);protocol_path=OUT/'protocol.json'
    if protocol_path.exists():
        protocol=json.loads(protocol_path.read_text());assert protocol['archive_sha256']==digest(archive)
        return protocol
    blocked=known_hashes();videos=[];excluded=Counter();duplicates={}
    with zipfile.ZipFile(archive) as z:
        labels,groups=metadata_labels(z);eligible=[];unlabelled=[]
        for info in z.infolist():
            if info.is_dir() or '__MACOSX' in info.filename or PurePosixPath(info.filename).suffix.lower() not in ('.mp4','.mov','.avi','.mkv'):continue
            inferred=folder_label(info.filename);label=labels.get(info.filename,inferred)
            if inferred is not None and label!=inferred:raise ValueError('Metadata/folder label conflict')
            if label is None:unlabelled.append(info.filename);continue
            if re.search(r'id\d+_id\d+_\d+|(?:Celeb-real|Celeb-synthesis|YouTube-real)/',info.filename,re.I):excluded['celeb_df_content']+=1;continue
            if info.file_size>250*1024**2:excluded['over_250MB_clip_limit']+=1;continue
            eligible.append((info,label))
        if not eligible:
            write_json(OUT/'status.json',{'state':'needs_labelled_video_data','video_members_without_labels':len(unlabelled),
                'examples':unlabelled[:10],'note':'Still images cannot validate temporal or motion branches. Numeric labels are not inferred.'})
            raise ValueError('No independently labelled external video cases found; inspect archive structure')
        eligible.sort(key=lambda pair:hashlib.sha256(pair[0].filename.encode()).hexdigest())
        dfd_groups=dfd_source_groups([i.filename for i,_ in eligible])
        counts=Counter()
        for info,label in eligible:
            if shutil.disk_usage(ROOT).free<info.file_size+2*1024**3:raise RuntimeError('Insufficient disk space for selected external cases')
            content=z.read(info);sha=hashlib.sha256(content).hexdigest()
            if sha in blocked:excluded['previously_used_exact_files']+=1;continue
            if sha in duplicates:
                assert duplicates[sha]==label,'Identical video has conflicting external labels'
                excluded['duplicate_archive_files']+=1;continue
            duplicates[sha]=label
            target=ROOT/'data/transfer_external_v1/raw'/(sha+PurePosixPath(info.filename).suffix.lower());target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert digest(target)==sha
            else:target.write_bytes(content)
            videos.append({'video_id':'external:'+info.filename,'video_path':str(target),'video_sha256':sha,
                'label':label,'domain':'external_archive','split':'external_test','member':info.filename,
                'group_id':'external:'+groups.get(info.filename,dfd_groups.get(info.filename,info.filename)),
                'source_ids':['external:'+groups.get(info.filename,dfd_groups.get(info.filename,info.filename))],
                'manipulation_type':'external_fake' if label else 'youtube','compression':'external'})
            counts[label]+=1
        assert all(counts[label]>0 for label in (0,1)),'External evaluation needs both genuine and manipulated cases'
    protocol={'archive':str(archive),'archive_sha256':digest(archive),'videos':videos,'class_counts':dict(counts),
        'eligible_video_members':len(eligible),'unlabelled_members':len(unlabelled),'exclusions':dict(excluded),
        'sampling':'All labelled, previously unused byte-distinct videos, in deterministic filename-SHA order. No model predictions used for selection.',
        'limitations':['A labelled public subset is an external benchmark for this project, not an official private challenge score.',
            'Exact hash exclusions do not rule out transcoded copies or shared people. Source groups use supplied original-video metadata or conservative DFD actor/scene components. Actors can recur across components.',
            'The deployed primary-face policy is retained. Multi-face frames are recorded for diagnosis; a non-primary manipulation can be missed.']}
    write_json(protocol_path,protocol);return protocol


def predict_one(video):
    global PAIR
    path=OUT/'records'/(video['video_sha256']+'.json')
    if path.exists():
        record=json.loads(path.read_text());assert record['video']==video;return record
    if PAIR is None:PAIR=PairPredictor(OUT/'shared_cache')
    record={'video':video,'prediction':PAIR(video['video_path'])};write_json(path,record);return record


def main():
    OUT.mkdir(exist_ok=True);(OUT/'records').mkdir(exist_ok=True)
    while not (RUN/'final/report.json').exists():time.sleep(30)
    audit=RUN/'external_archive_audit.json'
    while not audit.exists():
        write_json(OUT/'status.json',{'state':'waiting_for_completed_archive','models_run':False});time.sleep(30)
    value=json.loads(audit.read_text());archive=Path(value['archive'])
    protocol=prepare(archive)
    original=json.loads((RUN/'final/selection_lock.json').read_text())
    assert model_files()==original['files_sha256'],'Selected model changed after fresh holdout'
    lock={'models_sha256':model_files(),'protocol_sha256':digest(OUT/'protocol.json'),
        'thresholds':original['thresholds'],'external_driver_sha256':digest(__file__),'selection':'Previously frozen candidates and original/recalibrated baselines; no external fitting or threshold changes.'}
    p=OUT/'selection_lock.json'
    if p.exists():assert json.loads(p.read_text())==lock
    else:write_json(p,lock)
    if (OUT/'report.json').exists():print('Preserving completed external report.',flush=True);return
    records=[];failures=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        tasks={pool.submit(predict_one,v):v for v in protocol['videos']}
        for f in as_completed(tasks):
            try:records.append(f.result())
            except Exception as e:failures.append({'video_id':tasks[f]['video_id'],'error':repr(e)});print('EXTERNAL ERROR',failures[-1],flush=True)
            if (len(records)+len(failures))%10==0:
                write_json(OUT/'status.json',{'state':'evaluating','completed':len(records),'expected':len(protocol['videos']),'failures':failures})
                print('Independent external transfer check',len(records),'/',len(protocol['videos']),'failures',len(failures),flush=True)
    if failures:raise RuntimeError('Resolve external inference failures before reporting')
    assert model_files()==lock['models_sha256'] and digest(__file__)==lock['external_driver_sha256']
    report={'split':'independent_external_archive','protocol_sha256':digest(OUT/'protocol.json'),'class_counts':protocol['class_counts'],
        'scores':summarize_records(records,lock['thresholds']),'selection_lock_sha256':digest(p),
        'limitations':protocol['limitations'],'model_updates_using_this_archive':False}
    write_json(OUT/'report.json',report);write_json(OUT/'status.json',{'state':'complete','completed':len(records),'expected':len(records),'failures':[]})
    print('COMPLETE independent external transfer evaluation.',flush=True)


if __name__=='__main__':main()
