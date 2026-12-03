"""Fusion invariants: missing evidence, model identity and recheck propagation."""
import json
from copy import deepcopy

import numpy as np
import pytest

from src.fusion import BRANCHES, FusionPredictor, predict
from src.train_fusion import split_groups


@pytest.fixture
def model(tmp_path):
    member = {'hidden': 0, 'gate_weight': np.zeros((4,18)).tolist(), 'gate_bias': [0.,1.,2.,3.],
              'raw_scale': [.54132485]*4, 'offset': [0.]*4, 'bias': 0.}
    packet = {'format': 'adaptive_score_fusion_v1', 'model_id': 'fixture', 'threshold': .6,
              'members': [member], 'calibration': {'slope': 1., 'bias': 0.}}
    path = tmp_path/'model.json'; path.write_text(json.dumps(packet))
    return packet, FusionPredictor(path)


def branches(scores):
    return {b:{'status':'complete','score':s} for b,s in zip(BRANCHES,scores,strict=True)}


def test_missing_and_invalid_predictions_have_zero_weight(model):
    packet, _ = model
    p, w, count, _ = predict(packet, [[.2,.8,None,float('nan')],[None,None,None,None]])
    assert np.isfinite(p).all() and count.tolist()==[2,0]
    np.testing.assert_allclose(w[0].sum(),1)
    assert w[0,2]==w[0,3]==0 and w[1].sum()==0


def test_single_branch_abstains_and_status_overrides_numeric_score(model):
    _, predictor = model
    values = branches([.9,.9,None,None]);values['temporal']['status']='insufficient_evidence'
    result = predictor(values)
    assert result['prediction']=='inconclusive' and result['score'] is None
    assert result['available_branches']==1


def test_rechecks_get_their_own_fusion_decision_without_changing_branch_results(model):
    _, predictor = model
    result = {'prediction':'authentic','branches':branches([.9]*4),
              'recheck':{'result':{'branches':branches([.1]*4)}}}
    original = deepcopy(result['branches'])
    predictor.attach(result)
    assert result['fusion']['prediction']=='manipulated'
    assert result['recheck']['result']['fusion']['prediction']=='authentic'
    assert result['prediction']=='authentic' and result['branches']==original


def test_score_boundaries_and_monotonic_fixed_weights_are_finite(model):
    packet, _ = model
    p, w, _, _ = predict(packet, [[0]*4,[.5]*4,[1]*4])
    assert 0<=p[0]<p[1]<p[2]<=1
    np.testing.assert_allclose(w.sum(axis=1),1)


def test_wrong_branch_checkpoint_is_rejected(model,tmp_path):
    packet, _ = model
    packet['branch_bindings']={b:{'sha256':'0'*64} for b in BRANCHES}
    path=tmp_path/'bound.json';path.write_text(json.dumps(packet))
    with pytest.raises(ValueError,match='does not match branch'):
        FusionPredictor(path,dict.fromkeys(BRANCHES,path))


def test_source_groups_cannot_cross_development_partitions():
    rows=[{'domain':domain,'group_id':f'group-{i}','video_id':f'{domain}:{i}:{j}'}
          for domain in ('FF++','Celeb-DF') for i in range(20) for j in range(4)]
    assignments=split_groups(rows)
    assert assignments==split_groups(list(reversed(rows)))
    for domain in ('FF++','Celeb-DF'):
        assert set(assignments[(domain,f'group-{i}')] for i in range(20))=={0,1,2,3,'calibration'}
