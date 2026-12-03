"""Deploy a validated bounded correction without altering frozen parent models."""
import argparse
import json
from pathlib import Path
import sys
from . import predict_spatial
from .full_ffpp import digest
from .improved_predictor import ROOT
from .predict_retention import RetentionPredictor
from .anchored_fusion import predict
from .fusion import BRANCHES


class AnchoredPredictor:
    def __init__(self,path):
        self.config=json.loads(Path(path).read_text());assert self.config['format']=='anchored_pipeline_v1'
        assert digest(ROOT/self.config['inner_model'])==self.config['inner_sha256']
        assert digest(ROOT/self.config['weights'])==self.config['weights_sha256']
        for p,sha in self.config['sources_sha256'].items():assert digest(ROOT/p)==sha
        self.inner=RetentionPredictor(ROOT/self.config['inner_model']);self.model=json.loads((ROOT/self.config['weights']).read_text())
    def attach(self,video,data):
        self.inner.attach(video,data)
        def replace(result):
            row={'original_scores':[result['branches'][b]['reference_score'] for b in BRANCHES],
                 'branch_scores':[result['branches'][b]['adapted_score'] for b in BRANCHES]}
            p,n,delta,_=predict(self.model,[row]);ready=n[0]>=2
            result['fusion']={'status':'complete' if ready else 'insufficient_evidence','score':float(p[0]) if ready else None,
                'prediction':'inconclusive' if not ready else 'manipulated' if p[0]>=self.model['threshold'] else 'authentic',
                'decision_threshold':self.model['threshold'],'available_branches':int(n[0]),'model_id':'anchored_v1',
                'correction_logit':float(delta[0]),'score_type':'reference-anchored fusion score; not a probability guarantee'}
            if result.get('recheck',{}).get('result') is not None:replace(result['recheck']['result'])
        replace(data);return data


def main():
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--improvement-model',type=Path,required=True)
    args,remaining=parser.parse_known_args();pipeline=AnchoredPredictor(args.improvement_model)
    sys.argv=[sys.argv[0],*remaining];predict_spatial.main()
    path=Path(remaining[remaining.index('--output')+1]);video=Path(remaining[remaining.index('--video')+1]);data=json.loads(path.read_text())
    pipeline.attach(video,data);temp=path.with_suffix('.anchored.tmp');temp.write_text(json.dumps(data,allow_nan=False));temp.replace(path)
    print(json.dumps({'fusion':data['fusion']},indent=2),flush=True)


if __name__=='__main__':main()
