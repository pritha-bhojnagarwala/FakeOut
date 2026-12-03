"""Apply the selected improvement pipeline after the frozen baseline inference."""
import argparse
import json
from pathlib import Path
import sys
from . import predict_spatial
from .improved_predictor import ImprovedPredictor,ROOT


def main():
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--improvement-model',type=Path,required=True)
    args,remaining=parser.parse_known_args();pipeline=ImprovedPredictor(args.improvement_model)
    descriptor=pipeline.config['branches']['motion']
    if descriptor['family']=='motion_partial':
        if '--motion-model' in remaining:remaining[remaining.index('--motion-model')+1]=str(ROOT/descriptor['source_motion_model'])
        else:remaining.extend(['--motion-model',str(ROOT/descriptor['source_motion_model'])])
    sys.argv=[sys.argv[0],*remaining];predict_spatial.main()
    path=Path(remaining[remaining.index('--output')+1]);video=Path(remaining[remaining.index('--video')+1])
    data=json.loads(path.read_text());pipeline.attach(video,data)
    temporary=path.with_suffix('.improved.tmp');temporary.write_text(json.dumps(data,allow_nan=False));temporary.replace(path)
    print(json.dumps({'fusion':data['fusion']},indent=2),flush=True)


if __name__=='__main__':main()
