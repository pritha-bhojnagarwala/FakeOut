"""Feature and fusion invariants for the separated improvement campaign."""
import numpy as np
import pytest
import torch

from src.improvement_features import spectrum,crop_quality
from src.improvement_models import BranchHead,score_record
from src.improvement_ensemble import design,ensemble_predict
from src.improvement_motion import features as motion_features
from src.train_fusion import Gate
from src.train_improvement_branches import TrainingData


@pytest.mark.parametrize('pixels',[np.zeros((224,224,3),dtype='uint8'),np.full((224,224,3),255,dtype='uint8'),np.random.default_rng(1).integers(0,256,(224,224,3),dtype='uint8')])
def test_spectral_maps_handle_dark_bright_and_textured_faces(pixels):
    values=spectrum(pixels)
    assert values.shape==(3,32,32) and np.isfinite(values).all() and np.max(np.abs(values))<=5
    assert np.isfinite(crop_quality(pixels)).all()


def test_missing_branches_cannot_leak_their_window_summaries():
    row={'branch_scores':[.1,None,.8,.3],'quality':[.2]*6,'window_summaries':list(range(9))}
    f,z,mask=design([row]);assert f.shape==(1,33)
    assert not mask[0,1] and np.all(f[0,27:30]==0)


def test_fusion_never_uses_identity_dataset_or_label_as_input():
    a={'branch_scores':[.1,.2,.3,.4],'quality':[.2]*6,'window_summaries':[.1]*9,'label':0,'domain':'FF++','video_id':'real'}
    b={**a,'label':1,'domain':'different','video_id':'fake'}
    for x,y in zip(design([a]),design([b]),strict=True):np.testing.assert_array_equal(x,y)


def test_partial_motion_keeps_missing_evidence_distinct_from_a_real_score():
    values=motion_features(np.asarray([[np.nan,.5,.9],[.5,.5,.9]]))
    assert np.isfinite(values).all() and values[0,0]==values[1,0]==0
    assert values[0,3]==0 and values[1,3]==1


@pytest.mark.parametrize('kind',['gru','delta_gru'])
def test_temporal_padding_does_not_change_observed_prediction(kind):
    torch.manual_seed(1);model=BranchHead(kind).eval();x=torch.randn(2,8,512);x[1]=x[0];x[1,3:]=torch.randn(5,512)*100
    with torch.inference_mode():values=model(x,torch.tensor([3,3]))
    torch.testing.assert_close(values[0],values[1],atol=1e-6,rtol=1e-6)


def test_array_runtime_abstains_on_too_few_real_observations():
    model=BranchHead('linear_anchor').eval()
    record={'windows':[],'arrays':{'features':np.zeros((2,512),dtype='float32')}}
    assert score_record(model,record,torch.device('cpu')) is None


def test_quality_gate_torch_and_numpy_match():
    torch.manual_seed(2);model=Gate(8);model.layer=torch.nn.Linear(33,8);model.eval()
    rows=[{'branch_scores':[.1,.2,None,.8],'quality':[.2]*6,'window_summaries':[.3]*9}]
    f,z,mask=design(rows)
    with torch.inference_mode():reference=model(torch.tensor(f,dtype=torch.float32),torch.tensor(z,dtype=torch.float32),torch.tensor(mask)).sigmoid().numpy()
    p,w,n,_=ensemble_predict({'family':'gate','uses_quality':True,'members':[model.export()]},rows)
    np.testing.assert_allclose(p,reference,atol=1e-6);assert w[0,2]==0 and n[0]==3


def test_hard_example_mining_preserves_class_mass():
    records=[]
    for i,label in enumerate((0,0,1,1)):
        records.append({'video':{'video_id':str(i),'label':label,'domain':'FF++','manipulation_type':'fake' if label else 'real'},
                        'arrays':{'features':np.zeros((4,512),dtype='float32')},'windows':[]})
    data=TrainingData(records,'linear_anchor');before=data.base_mass.copy()
    data.hard_examples(np.asarray([.1,2.,.2,3.]),np.ones(4))
    assert data.mass[0]<data.mass[4] and data.mass[8]<data.mass[12]
    np.testing.assert_allclose([data.mass[:8].sum(),data.mass[8:].sum()],[before[:8].sum(),before[8:].sum()],rtol=1e-6)
