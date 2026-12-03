import io
import json
import zipfile
import pytest

from src.evaluate_transfer_external import folder_label,metadata_labels
from src.evaluate_transfer import validation_gate


def test_external_folder_labels_do_not_reverse_real_and_fake():
    assert folder_label('DFD_original sequences/actors/clip.mp4')==0
    assert folder_label('DFD_manipulated_sequences/clip.mp4')==1
    assert folder_label('real_fake_dataset/test/FAKE/clip.mp4')==1
    assert folder_label('test/clip.mp4') is None
    with pytest.raises(ValueError):folder_label('fake/real/clip.mp4')


def test_metadata_accepts_named_labels_and_refuses_numeric_guessing():
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        z.writestr('part/metadata.json',json.dumps({'a.mp4':{'label':'REAL'},'b.mp4':{'label':'FAKE','original':'a.mp4'},'c.mp4':{'label':1}}))
    stream.seek(0)
    with zipfile.ZipFile(stream) as z:labels,groups=metadata_labels(z)
    assert labels=={'part/a.mp4':0,'part/b.mp4':1}
    assert groups['part/a.mp4']==groups['part/b.mp4']


def test_high_fake_detection_cannot_override_false_positive_gate():
    candidate={'Celeb-DF':{'balanced_accuracy':.9,'roc_auc':.9,'false_positive_rate':.2},'FF++':{'balanced_accuracy':.9,'roc_auc':.9,'false_positive_rate':.05}}
    baseline={'Celeb-DF':{'balanced_accuracy':.6,'roc_auc':.8},'FF++':{'balanced_accuracy':.85,'roc_auc':.9}}
    r={'candidate':{'by_domain':candidate},'baseline_recalibrated':{'by_domain':baseline},'baseline_original_cutoff':{'by_domain':baseline}}
    assert not validation_gate({'spatial':r})['spatial']['eligible']
    candidate['Celeb-DF']['false_positive_rate']=.09
    assert validation_gate({'spatial':r})['spatial']['eligible']


def test_nonlinear_mouth_head_is_compatible_with_existing_inference():
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from src.train_mouth_motion import predict
    x=np.random.default_rng(4).normal(size=(100,8));y=(x[:,0]>0).astype(int)
    classifier=HistGradientBoostingClassifier(max_iter=3,min_samples_leaf=5,random_state=4).fit(x,y)
    identity=StandardScaler(with_mean=False,with_std=False).fit(x)
    np.testing.assert_allclose(predict({'scaler':identity,'classifier':classifier},x),classifier.predict_proba(x)[:,1])
