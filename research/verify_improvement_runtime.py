"""Compare live CPU inference against cached validation predictions before tests."""
import json
import numpy as np
import torch
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN,initialize
from .improved_predictor import ImprovedPredictor
from .predict_spatial import predict_video
from .improvement_ensemble import ensemble_predict


def main():
    m=initialize();torch.set_num_threads(1);pipeline=ImprovedPredictor(RUN/'model.json')
    rows=json.loads((RUN/'selection/development_scores.json').read_text());lookup={r['video_id']:r for r in rows}
    chosen=[]
    for domain,label in [('FF++',0),('Celeb-DF',1)]:
        chosen.append(next(v for v in m['videos'] if v['partition']=='branch_selection' and v['domain']==domain and v['label']==label and v.get('selected_primary_crops',0)>=3))
    reports=[]
    for v in chosen:
        motion=pipeline.config['branches']['motion'];motion_model=ROOT/(motion['source_motion_model'] if motion['family']=='motion_partial' else 'runs/motion_upgrade_hybrid_v1/model.json')
        data=predict_video(v['video_path'],ROOT/'runs/spatial_full_local_fresh_v1/selected.pt',torch.device('cpu'),
            temporal_run=ROOT/'runs/temporal_gru_v1',frequency_report=ROOT/'runs/frequency_fft_v1/report.json',motion_model=motion_model)
        pipeline.attach(v['video_path'],data);expected=lookup[v['video_id']]
        for name,score in zip(('spatial','temporal','frequency','motion'),expected['branch_scores'],strict=True):
            value=data['branches'][name]['score'];assert (score is None)==(value is None),(v['video_id'],name)
            if score is not None:np.testing.assert_allclose(value,score,atol=2e-4,rtol=2e-4,err_msg=v['video_id']+':'+name)
        from .extract_motion_upgrade import digest_text
        with np.load(RUN/'features'/(digest_text(v['video_id'])+'.npz'),allow_pickle=False) as arrays:quality=arrays['quality'].tolist()
        row={**expected,'quality':quality};score=ensemble_predict(pipeline.fusion,[row])[0][0]
        np.testing.assert_allclose(data['fusion']['score'],score,atol=2e-4,rtol=2e-4)
        reports.append({'video_id':v['video_id'],'passed':True,'fusion_score':float(score)})
        print('Improved runtime verified',v['video_id'],flush=True)
    write_json(RUN/'runtime_verification.json',{'passed':True,'model_sha256':digest(RUN/'model.json'),'validation_only':True,'examples':reports})


if __name__=='__main__':main()
