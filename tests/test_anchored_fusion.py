"""Bounded corrections and non-model display adaptation keep evidence honest."""
from copy import deepcopy
import numpy as np
from src.anchored_fusion import design,predict
from app.server import branch_display_scores


def reference():
    return {'members':[{'hidden':0,'gate_weight':np.zeros((4,18)).tolist(),'gate_bias':[0.]*4,
        'raw_scale':[.54132485]*4,'offset':[0.]*4,'bias':0.}], 'calibration':{'slope':1.,'bias':0.},'threshold':.5}


def test_zero_correction_reproduces_reference_and_changes_are_bounded():
    row={'original_scores':[.1,.9,.4,.8],'branch_scores':[.2,.8,.5,.7]}
    f,offset,count=design([row],reference())
    model={'reference':reference(),'maximum_correction':2.,'members':[{'weight':[0.]*f.shape[1],'bias':0.}]}
    p,n,delta,raw=predict(model,[row]);np.testing.assert_allclose(raw,offset);assert delta[0]==0
    model['members'][0]['bias']=100
    p,n,delta,raw=predict(model,[row]);assert delta[0]<=2. and n[0]==4


def test_display_uses_selected_branch_and_retains_original_evidence():
    data={'fusion':{'model_id':'anchored_v1','score':.8},'branches':{'spatial':{'score':.7,'adapted_score':.4,'reference_score':.9,'status':'complete'}}}
    before=deepcopy(data['fusion']);branch_display_scores(data)
    assert data['branches']['spatial']['score']==.4
    assert data['branches']['spatial']['version_ensemble_score']==.7 and data['fusion']==before
