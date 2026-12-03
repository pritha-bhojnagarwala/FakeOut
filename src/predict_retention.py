"""Version-ensemble inference without changing either frozen parent pipeline."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from . import predict_spatial
from .full_ffpp import digest
from .fusion import BRANCHES
from .improved_predictor import ImprovedPredictor,ROOT
from .improvement_models import score_record
from .retention_fusion import predict


class RetentionPredictor:
    def __init__(self,path):
        self.path=Path(path);self.config=json.loads(self.path.read_text())
        assert self.config['format']=='retention_pipeline_v1'
        assert digest(ROOT/self.config['parent_model'])==self.config['parent_sha256']
        assert digest(ROOT/self.config['weights'])==self.config['weights_sha256']
        for p,sha in self.config['sources_sha256'].items():assert digest(ROOT/p)==sha
        self.parent=ImprovedPredictor(ROOT/self.config['parent_model'])
        assert self.parent.config['branches']['motion']['family']=='current','This retention version requires the original motion reference.'
        self.model=json.loads((ROOT/self.config['weights']).read_text())

    def attach(self,video,data):
        originals={};observations={}
        def remember(result):
            originals[id(result)]=[result['branches'][b].get('score') if result['branches'][b].get('status')=='complete' else None for b in BRANCHES]
            if result.get('recheck',{}).get('result') is not None:remember(result['recheck']['result'])
        remember(data);original_observations=self.parent.observations
        def cached(video,result):
            if id(result) not in observations:observations[id(result)]=original_observations(video,result)
            return observations[id(result)]
        self.parent.observations=cached
        try:self.parent.attach(video,data)
        finally:self.parent.observations=original_observations
        def replace(result):
            adapted=[result['branches'][b]['score'] for b in BRANCHES];record=observations[id(result)];summaries=[]
            for b in BRANCHES[:3]:
                detail=score_record(self.parent.heads[b],record,self.parent.device,details=True) if b in self.parent.heads else None
                summaries.extend(detail['window_summary'] if detail else [0.,0.,0.])
            row={'original_scores':originals[id(result)],'branch_scores':adapted,'quality':record['arrays']['quality'].tolist(),'window_summaries':summaries}
            p,w,group,n,_,expert=predict(self.model,[row]);ready=n[0]>=2
            for i,b in enumerate(BRANCHES):
                value=result['branches'][b];available=w[0,i]>0
                value.update(score=float(group[0,i]) if available else None,status='complete' if available else 'insufficient_evidence',
                    score_type='learned ensemble of original and improved branch versions',reference_score=originals[id(result)][i],adapted_score=adapted[i],
                    version_weights=(expert[0,i*2:i*2+2]/w[0,i]).tolist() if available else [0.,0.],pipeline_model_id='retention_v1')
                value.pop('decision_threshold',None)
            result['fusion']={'status':'complete' if ready else 'insufficient_evidence','score':float(p[0]) if ready else None,
                'prediction':'inconclusive' if not ready else 'manipulated' if p[0]>=self.model['threshold'] else 'authentic',
                'decision_threshold':self.model['threshold'],'available_branches':int(n[0]),'weights':dict(zip(BRANCHES,w[0].tolist(),strict=True)),
                'model_id':'retention_v1','score_type':'learned version-retaining fusion score; not a probability guarantee'}
            if result.get('recheck',{}).get('result') is not None:replace(result['recheck']['result'])
        replace(data);return data


def main():
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--improvement-model',type=Path,required=True)
    args,remaining=parser.parse_known_args();pipeline=RetentionPredictor(args.improvement_model)
    sys.argv=[sys.argv[0],*remaining];predict_spatial.main()
    path=Path(remaining[remaining.index('--output')+1]);video=Path(remaining[remaining.index('--video')+1]);data=json.loads(path.read_text())
    pipeline.attach(video,data);temp=path.with_suffix('.retained.tmp');temp.write_text(json.dumps(data,allow_nan=False));temp.replace(path)
    print(json.dumps({'fusion':data['fusion']},indent=2),flush=True)


if __name__=='__main__':main()
