"""Shard remaining frozen external replay records, resuming the parent safely.

No model, threshold, extractor or training data changes. The parent's currently
pending video is reserved exclusively for it; worker record sets are disjoint.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN
from .recovery_common import replay_sets


def shard(path):
    from . import evaluate_improvements as evaluator
    manifest=json.loads(Path(path).read_text());out=Path(path).parent
    evaluator.replay_sets=lambda:{'dfd_replay':manifest['videos']}
    evaluator.status=lambda stage,**details:write_json(out/'status.json',{'stage':stage,**details})
    original=evaluator.write_json
    class Finished(Exception):pass
    def output(target,value):
        target=Path(target)
        if target==RUN/'evaluation/dfd_replay/report.json':
            original(out/'report.json',value);raise Finished()
        if target==RUN/'evaluation/complete.json':target=out/'complete.json'
        return original(target,value)
    evaluator.write_json=output
    try:evaluator.main()
    except Finished:pass
    assert all((RUN/'evaluation/dfd_replay/records'/(v['video_sha256']+'.json')).exists() for v in manifest['videos'])
    write_json(out/'complete.json',{'state':'complete','records':len(manifest['videos']),'canonical_cohort_report_by_parent':True})


def coordinate():
    out=RUN/'evaluation/parallel_external';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    candidates=[]
    for line in subprocess.check_output(['ps','-axo','pid=,command='],text=True).splitlines():
        parts=line.strip().split(None,1)
        if len(parts)<2:continue
        try:tokens=shlex.split(parts[1])
        except ValueError:continue
        if any(tokens[i:i+2]==['-m','src.evaluate_improvements'] for i in range(len(tokens)-1)):candidates.append(int(parts[0]))
    assert len(candidates)==1,'Expected exactly one original full replay process'
    parent=candidates[0];children=[];paused=False
    def stop(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        os.kill(parent,signal.SIGSTOP);paused=True
        videos=replay_sets()['dfd_replay'];records=RUN/'evaluation/dfd_replay/records'
        remaining=[v for v in videos if not (records/(v['video_sha256']+'.json')).exists()]
        assert len(remaining)>100,'External replay already near completion'
        reserved=remaining[0];assignments=[remaining[1::2],remaining[2::2]]
        assert not {v['video_sha256'] for v in assignments[0]}&{v['video_sha256'] for v in assignments[1]}
        write_json(out/'protocol.json',{'parent_pid':parent,'reserved_pending_video':reserved['video_id'],
            'worker_counts':[len(a) for a in assignments],'source_sha256':digest(__file__),'model_sha256':digest(RUN/'model.json'),
            'rule':'Identical sealed evaluator on disjoint video records; parent resumed in finally to write the canonical full-cohort report.'})
        for number,assigned in enumerate(assignments):
            directory=out/str(number);directory.mkdir(exist_ok=True);manifest=directory/'manifest.json';write_json(manifest,{'videos':assigned})
            with (directory/'progress.log').open('a') as log,(directory/'warnings.log').open('a') as err:
                child=subprocess.Popen([sys.executable,'-u','-m','src.parallel_external_replay','--shard',str(manifest)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=err)
            children.append(child)
        while any(child.poll() is None for child in children):
            if any(child.poll() is not None and child.returncode!=0 for child in children):raise RuntimeError('An external replay shard failed')
            time.sleep(5)
        assert all(child.returncode==0 for child in children)
        write_json(out/'complete.json',{'state':'complete','parent_pid':parent,'reserved_video_for_parent':reserved['video_id']})
    finally:
        for child in children:
            if child.poll() is None:child.terminate()
        if paused:
            try:os.kill(parent,signal.SIGCONT)
            except ProcessLookupError:pass
        print('Resumed original full-cohort evaluator',parent,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--shard');args=parser.parse_args()
    shard(args.shard) if args.shard else coordinate()


if __name__=='__main__':main()
