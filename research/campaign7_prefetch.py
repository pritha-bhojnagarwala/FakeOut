"""Prepare identical derived activations ahead of use; atomically publish whole caches.

Only resource scheduling changes. The locked campaign7_video implementation,
weights, pixels, storage format and configuration are reused unchanged.
"""
import argparse,fcntl,os,shutil,time,traceback
from .campaign7_common import ROOT,RUN,manifest,read,key
from .full_ffpp import digest,write_json
from . import campaign7_video as video


def main():
    parser=argparse.ArgumentParser();parser.add_argument('view',choices=('aligned','degraded'));view=parser.parse_args().view
    complete=RUN/('prefetch_'+view+'_complete.json');status_path=RUN/('prefetch_'+view+'_status.json')
    with (RUN/('prefetch_'+view+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if complete.exists():return
        scratch=RUN/('prefetch_'+view);scratch.mkdir(exist_ok=True)
        for name in ('clips','warmup'):
            link=scratch/name
            if not link.exists():link.symlink_to(RUN/name,target_is_directory=True)
        video.RUN=scratch
        def status(stage,**kw):write_json(status_path,{'stage':stage,**kw});print(stage,kw,flush=True)
        video.status=status
        def ready():
            for v in manifest()['videos']:
                if v['partition']=='excluded_identity' or (view=='degraded' and v['partition']!='train'):continue
                p=RUN/'clips'/(key(v['video_id'])+'.json')
                while not p.exists():
                    if (RUN/'clips/complete.json').exists():raise RuntimeError('Missing crop despite completion seal: '+v['video_id'])
                    try:os.kill(read(RUN/'jobs.json')['clips_pid'],0)
                    except ProcessLookupError:raise RuntimeError('Crop preparation stopped before '+v['video_id'])
                    time.sleep(5)
                yield read(p)
        try:
            video.torch.set_num_threads(1);video.prepare_prefix(ready(),view)
            source=scratch/'prefix'/view;target=RUN/'prefix'/view;target.parent.mkdir(exist_ok=True);published=False
            # No per-file copying into a directory that the trainer may be filling.
            # Atomic rename either publishes the completed cache or leaves its own cache intact.
            finished=all((RUN/'video'/kind/'selection_lock.json').exists() for kind in ('joint_aligned','augmented','consistent'))
            if not finished and not target.exists():
                try:source.rename(target);published=True
                except OSError:
                    finished=all((RUN/'video'/kind/'selection_lock.json').exists() for kind in ('joint_aligned','augmented','consistent'))
            if not finished and not target.exists():raise
            cfg=read((target if published else source)/'config.json');assert cfg['source_sha256']==digest(ROOT/'src/campaign7_video.py')
            write_json(complete,{'prepared':True,'published':published,'identical_locked_preprocessing':True,'config':cfg})
            for name in ('clips','warmup'):(scratch/name).unlink()
            shutil.rmtree(scratch);status('complete',published=published)
        except Exception as error:status('failed',error=repr(error),traceback=traceback.format_exc());raise

if __name__=='__main__':main()
