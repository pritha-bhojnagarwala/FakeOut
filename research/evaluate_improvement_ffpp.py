"""Run the already-sealed FF++ replay alongside slower external decoding.

Uses the identical evaluator and frozen choices, with disjoint output records.
The parent job's overall completion marker is deliberately not written here.
"""
from pathlib import Path
from . import evaluate_improvements as evaluator
from .full_ffpp import digest,write_json
from .improvement_policy import RUN
from .recovery_common import replay_sets


def main():
    splits=replay_sets();ff=splits['ffpp_replay']
    assert not {v['video_sha256'] for v in ff}&{v['video_sha256'] for name,videos in splits.items() if name!='ffpp_replay' for v in videos}
    write_json(RUN/'evaluation/parallel_ffpp.json',{'source_sha256':digest(__file__),'model_sha256':digest(RUN/'model.json'),
        'scope':'Only frozen FF++ records; same evaluator, no fitting or selection.'})
    evaluator.replay_sets=lambda:{'ffpp_replay':ff}
    original=evaluator.write_json
    def output(path,value):
        path=Path(path)
        if path==RUN/'evaluation/complete.json':path=RUN/'evaluation/ffpp_parallel_complete.json'
        return original(path,value)
    evaluator.write_json=output;evaluator.main()


if __name__=='__main__':main()
