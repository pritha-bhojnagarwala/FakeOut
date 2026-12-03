"""Frozen timing-mismatch evaluation on all genuine official LAV-DF test clips."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path, PurePosixPath
import shutil
import time
import zipfile
import zlib

import joblib
import torch

from .full_ffpp import digest, write_json
from .lavdf_data import SplitArchive
from .lip_audio import OFFSETS
from .lip_audio_classifier import probabilities
from .motion import LANDMARKER
from .train_lip_audio import extract_job, arrays, pooled, metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-ffpp',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();torch.set_num_threads(1)
    output=Path('runs/lip_audio_final_test_v1');output.mkdir(exist_ok=True)
    records=output/'records';records.mkdir(exist_ok=True)
    root=Path('data/lavdf');model_path=Path('runs/lip_audio_heads_v1/model.json')
    model=json.loads(model_path.read_text());weights=model_path.parent/'classifier.joblib'
    assert digest(Path(__file__).with_name('lip_audio.py'))==model['extractor_sha256']
    assert digest(Path(__file__).with_name('lip_audio_classifier.py'))==model['head_sha256']
    assert digest(LANDMARKER)==model['landmarker_sha256'] and digest(weights)==model['weights_sha256']
    metadata=json.loads((root/'metadata.min.json').read_text());by_id={r['file']:r for r in metadata}
    videos=[r for r in metadata if r['split']=='test' and r['n_fakes']==0 and not r['modify_video'] and not r['modify_audio']]
    assert len(videos)==6906
    for r in metadata:
        assert PurePosixPath(r['file']).parts[0]==r['split']
        if r['original'] is not None:assert by_id[r['original']]['split']==r['split']
    paths=[model_path,weights,LANDMARKER,root/'metadata.min.json',Path(__file__)]
    paths += [Path(__file__).with_name(n) for n in ('lip_audio.py','lip_audio_classifier.py','train_lip_audio.py','motion.py','motion_measurements.py','face_tracking.py','video_utils.py')]
    parts=sorted((root/'archives').glob('LAV-DF.zip.[0-9][0-9][0-9]'));assert len(parts)==24
    lock={'files_sha256':{str(p.resolve()):digest(p) for p in paths},'expected':len(videos),
        'threshold':model['threshold'],'window_threshold':model['window_threshold'],'offsets':list(OFFSETS),
        'archive_expected_sha256':{str(p):p.with_suffix(p.suffix+'.sha256').read_text().strip() for p in parts},
        'selection':'All genuine official test clips, predefined offsets and frozen existing timing head. No fitting or threshold adjustment.'}
    lock_path=output/'selection_lock.json'
    if lock_path.exists():assert json.loads(lock_path.read_text())==lock
    else:write_json(lock_path,lock)
    if (output/'report.json').exists():print('Preserving completed timing test.',flush=True);return
    if args.wait_for_ffpp:
        write_json(output/'status.json',{'state':'waiting_for_ffpp','expected':len(videos),'completed':0})
        print('Frozen lip/audio test queued after FF++ to reuse available CPU workers.',flush=True)
        while not Path('runs/final_remaining_branches_v1/report.json').exists():time.sleep(30)
    for p in parts:assert digest(p)==lock['archive_expected_sha256'][str(p)]
    write_json(output/'protocol.json',{'videos':videos,'metadata_sha256':digest(root/'metadata.min.json')})
    with SplitArchive(parts) as stream,zipfile.ZipFile(stream) as archive:
        for i,video in enumerate(videos,1):
            rel=PurePosixPath(video['file']);assert not rel.is_absolute() and '..' not in rel.parts
            target=root/'raw'/video['file'];info=archive.getinfo('LAV-DF/'+video['file'])
            if target.exists():assert target.stat().st_size==info.file_size and zlib.crc32(target.read_bytes())==info.CRC
            else:
                target.parent.mkdir(exist_ok=True)
                pending=target.with_suffix('.mp4.part')
                with archive.open(info) as source,pending.open('wb') as destination:shutil.copyfileobj(source,destination)
                assert pending.stat().st_size==info.file_size
                pending.replace(target)
            if i%500==0:print('Prepared official timing test',i,'/',len(videos),flush=True)
    start=time.monotonic();completed=[];failures=[]
    provenance={'selection_lock_sha256':digest(lock_path),'extractor_sha256':model['extractor_sha256']}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(extract_job,(v,str(records),provenance)):v for v in videos}
        for f in as_completed(futures):
            try:completed.append(f.result())
            except Exception as error:
                failures.append({'file':futures[f]['file'],'error':repr(error)});print('ERROR',failures[-1],flush=True)
            if (len(completed)+len(failures))%100==0 or len(completed)+len(failures)==len(videos):
                write_json(output/'status.json',{'state':'extracting','completed':len(completed),'expected':len(videos),
                    'failures':failures,'elapsed_seconds':time.monotonic()-start})
                print('Timing test',len(completed),'/',len(videos),'failures',len(failures),flush=True)
    if failures:raise RuntimeError('Resolve feature failures and resume before reporting')
    loaded=[json.loads(Path(p).read_text()) for p in completed]
    for record in loaded:assert digest(root/'raw'/record['video']['file'])==record['source_sha256']
    rows,x,_,_=arrays(loaded,'test')
    scores=probabilities(joblib.load(weights),x);video_scores=pooled(rows,scores)
    window_rows=[{**r,'target':int(r['offset_seconds']!=0),'score':float(s)} for r,s in zip(rows,scores,strict=True)]
    assert all(digest(p)==h for p,h in lock['files_sha256'].items())
    report={'split':'official_test','task':'Controlled audio/visual timing mismatch, not general deepfake detection',
        'expected_genuine_clips':len(videos),'covered_genuine_clips':len({r['file'] for r in rows}),
        'threshold':model['threshold'],'metrics':metrics(video_scores,model['threshold']),
        'window_metrics':metrics(window_rows,model['window_threshold']),
        'by_offset':{str(o):metrics([r for r in video_scores if r['offset_seconds'] in (0.,o)],model['threshold']) for o in OFFSETS},
        'scores':video_scores,'selection_lock_sha256':digest(lock_path),
        'limitations':['Eight shifted variants per clip are correlated, not independent new videos.',
            'Controlled energy/opening offsets do not establish phoneme recognition or general audio-deepfake accuracy.',
            'Genuine clips without usable visible speech abstain; coverage is reported.']}
    write_json(output/'report.json',report)
    write_json(output/'status.json',{'state':'complete','completed':len(videos),'expected':len(videos),'failures':[]})
    print('COMPLETE frozen lip/audio test',report['metrics'],'covered clips',report['covered_genuine_clips'],flush=True)


if __name__=='__main__':main()
