"""Evaluate the frozen website branches on an official Celeb-DF test list."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import time
import zipfile

import torch

from .evaluate_remaining_branches import frozen_files
from .full_ffpp import digest, write_json
from .predict_spatial import predict_video
from .train_full_spatial import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    archive_hash = digest(args.archive)
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        counts = Counter(PurePosixPath(n).parts[-2] for n in names if n.endswith('.mp4'))
        version = 'v1' if counts['Celeb-synthesis'] == 795 else 'v2' if counts['Celeb-synthesis'] == 5639 else None
        if version is None:
            raise ValueError('Unrecognized Celeb-DF archive; inspect before evaluation')
        listing = [n for n in names if PurePosixPath(n).name == 'List_of_testing_videos.txt']
        if len(listing) != 1:
            raise ValueError('Expected one official test list')
        raw_list = archive.read(listing[0]); lines = [line.split(maxsplit=1) for line in raw_list.decode().splitlines() if line.strip()]
        assert len(lines) == (100 if version == 'v1' else 518)
        prefix = str(PurePosixPath(listing[0]).parent)
        prefix = '' if prefix == '.' else prefix+'/'
        output = Path('runs')/('celeb_df_'+version+'_frozen_v1'); output.mkdir(parents=True, exist_ok=True)
        destination = Path('data')/('celeb_df_'+version)/'official_test'; destination.mkdir(parents=True,exist_ok=True)
        source_files = frozen_files()
        for path in ['src/evaluate_celeb_df.py','src/predict_spatial.py','src/spatial.py','src/train_temporal.py',
            'runs/spatial_full_local_fresh_v1/selected.pt','runs/temporal_gru_v1/best.pt',
            'runs/temporal_gru_v1/test_selection_lock.json','runs/temporal_gru_v1/test_selection_lock.sha256']:
            source_files[str(Path(path).resolve())]=digest(path)
        thresholds = {
            'spatial':json.loads(Path('runs/spatial_full_local_fresh_v1/report.json').read_text())['threshold_selection']['threshold'],
            'temporal':json.loads(Path('runs/temporal_gru_v1/test_selection_lock.json').read_text())['threshold'],
            'frequency':json.loads(Path('runs/frequency_fft_v1/report.json').read_text())['results']['dct_fft']['metrics']['overall']['threshold'],
            'motion':json.loads(Path('runs/motion_upgrade_hybrid_v1/report.json').read_text())['aggregate']['overall']['threshold']}
        lock = {'dataset':'Celeb-DF '+version,'archive_sha256':archive_hash,'test_list_sha256':hashlib.sha256(raw_list).hexdigest(),
            'files_sha256':source_files,'thresholds':thresholds,'expected':len(lines),
            'selection':'Official test list only. Previously deployed FF++ thresholds; no fitting or recalibration on Celeb-DF.'}
        lock_path = output/'selection_lock.json'
        if lock_path.exists():
            assert json.loads(lock_path.read_text()) == lock,'Frozen evaluation inputs changed'
        else:
            write_json(lock_path,lock);write_json(output/'started.json',{'utc':datetime.now(timezone.utc).isoformat()})
        if (output/'report.json').exists():
            print('Report already complete; preserving existing results.',flush=True);return
        # Prior known footage includes all FF++ and genuine LAV-DF records. An
        # exact-hash check cannot establish identity or transcoded-clip separation.
        manifest=json.loads(Path('data/spatial/full_local_v1/manifest.json').read_text())
        known={r['video_sha256'] for r in manifest['videos']}
        for path in Path('runs/lip_audio_v1/records').glob('*.json'):
            r=json.loads(path.read_text());known.add(r['source_sha256'])
        videos=[];duplicates=[]
        for label,relative in lines:
            rel=PurePosixPath(relative)
            assert not rel.is_absolute() and '..' not in rel.parts and rel.suffix=='.mp4'
            assert label in ('0','1')
            real=rel.parts[0] in ('Celeb-real','YouTube-real')
            assert real == (label=='1'),'Celeb-DF 1=real, 0=fake; unexpected label'
            content=archive.read(prefix+relative)  # Also checks each listed member CRC.
            checksum=hashlib.sha256(content).hexdigest()
            path=destination/relative;path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists(): assert digest(path)==checksum
            else: path.write_bytes(content)
            row={'video_id':relative,'video_path':str(path.resolve()),'video_sha256':checksum,'split':'external_test',
                'label':1-int(label),'group_id':relative,'manipulation_type':'youtube' if real else 'Celeb-DF',
                'compression':'external'}
            if checksum in known: duplicates.append(row)
            else: videos.append(row)
    assert len({v['video_sha256'] for v in videos})==len(videos),'Duplicate test members'
    write_json(output/'manifest.json',{'dataset':'Celeb-DF '+version,'videos':videos,'excluded_exact_duplicates':duplicates,
        'archive_counts':dict(counts),'label_mapping':'Archive 1=real,0=fake mapped to project 0=real,1=fake'})
    print('Independent frozen evaluation:',version,'official list',len(lines),'usable unique inputs',len(videos),
        'real',sum(v['label']==0 for v in videos),'fake',sum(v['label']==1 for v in videos),flush=True)
    records=output/'predictions';records.mkdir(exist_ok=True)
    complete=[];failures=[];start=time.monotonic()
    for video in videos:
        key=hashlib.sha256(video['video_id'].encode()).hexdigest(); path=records/(key+'.json')
        try:
            if path.exists():
                record=json.loads(path.read_text());assert record['video']==video
            else:
                result=predict_video(Path(video['video_path']),Path('runs/spatial_full_local_fresh_v1/selected.pt'),torch.device('cpu'),
                    temporal_run=Path('runs/temporal_gru_v1'),frequency_report=Path('runs/frequency_fft_v1/report.json'),
                    motion_model=Path('runs/motion_upgrade_hybrid_v1/model.json'))
                record={'video':video,'result':result};write_json(path,record)
            complete.append(record)
        except Exception as error:
            failures.append({'video_id':video['video_id'],'error':repr(error)});print('ERROR',failures[-1],flush=True)
        write_json(output/'status.json',{'state':'evaluating','completed':len(complete),'expected':len(videos),
            'failures':failures,'elapsed_seconds':time.monotonic()-start})
        print('Celeb-DF',version,len(complete),'/',len(videos),'failures',len(failures),'elapsed',round(time.monotonic()-start),'seconds',flush=True)
    if failures: raise RuntimeError('Resolve failures and resume; do not silently omit failed files')
    assert all(digest(p)==h for p,h in source_files.items()),'Frozen model or inference code changed'
    reports={}
    for branch in thresholds:
        rows=[];unavailable=[]
        for record in complete:
            v=record['video']; r=record['result'];b=r['branches'][branch]
            if b['status']=='complete' and b['score'] is not None:
                rows.append({**v,'score':b['score']})
            else: unavailable.append(v['video_id'])
        metrics=summarize(rows,thresholds[branch])['overall']
        reports[branch]={'metrics':metrics,'covered':len(rows),'expected':len(videos),'unavailable':unavailable,'scores':rows}
    common=set.intersection(*({r['video_id'] for r in b['scores']} for b in reports.values()))
    for branch,b in reports.items():
        b['common_coverage_metrics']=summarize([r for r in b['scores'] if r['video_id'] in common],thresholds[branch])['overall']
    write_json(output/'report.json',{'dataset':'Celeb-DF '+version,'split':'official_external_test','branches':reports,
        'common_coverage':len(common),'selection_lock_sha256':digest(lock_path),'excluded_exact_duplicates':len(duplicates),
        'limitations':['Small official v1 test is 38 real and 62 fake videos; report counts and avoid broad accuracy claims.' if version=='v1' else 'Use official v2 test list.',
            'Exact hash exclusions do not establish identity or transcoded-clip independence from web video pretraining.',
            'Video manipulation labels do not establish audio alignment or named physiological abnormality ground truth.',
            'No weights or thresholds were selected using this external test.']})
    write_json(output/'status.json',{'state':'complete','completed':len(complete),'expected':len(videos),'failures':[]})
    for name,b in reports.items(): print(name,b['metrics'],flush=True)
    print('COMPLETE independent frozen Celeb-DF',version,'evaluation.',flush=True)


if __name__=='__main__':
    main()
