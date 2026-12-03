"""Identify a completed external archive from headers without scoring data."""
from collections import Counter
import json
from pathlib import Path,PurePosixPath
import time
import zipfile
from .full_ffpp import write_json

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/transfer_v1'


def main():
    prior=None
    while True:
        candidates=sorted(ROOT.glob('archive*.zip'))
        for path in candidates:
            try:
                signature=(str(path),path.stat().st_size,path.stat().st_mtime_ns)
                if signature!=prior:prior=signature;continue
                with zipfile.ZipFile(path) as z:
                    files=[i for i in z.infolist() if not i.is_dir() and '__MACOSX' not in i.filename]
                    suffixes=Counter(PurePosixPath(i.filename).suffix.lower() for i in files)
                    video=[i.filename for i in files if PurePosixPath(i.filename).suffix.lower() in ('.mp4','.mov','.avi','.mkv')]
                    metadata=[i.filename for i in files if PurePosixPath(i.filename).name.lower().endswith(('.json','.csv','.txt','.md'))]
                    video_names=set(video)
                    result={'state':'headers_ready','archive':str(path),'archive_size':path.stat().st_size,
                        'suffix_counts':dict(suffixes),'video_count':len(video),'video_examples':video[:20],
                        'top_folders':dict(Counter(PurePosixPath(i.filename).parts[0] for i in files)),
                        'metadata_files':metadata[:100],'uncompressed_video_bytes':sum(i.file_size for i in files if i.filename in video_names),
                        'models_run':False,'reserved_for_external_test':True}
                    for name in metadata:
                        if PurePosixPath(name).name.lower()=='metadata.json' and z.getinfo(name).file_size<20*1024**2:
                            value=json.loads(z.read(name));result['metadata_example']=(next(iter(value.items())) if isinstance(value,dict) and value else value[:1]);break
                write_json(OUT/'external_archive_audit.json',result)
                print('External archive identified from headers:',result,flush=True);return
            except (OSError,zipfile.BadZipFile,json.JSONDecodeError):continue
        write_json(OUT/'external_archive_status.json',{'state':'waiting_for_completed_archive','models_run':False})
        time.sleep(30)


if __name__=='__main__':main()
