import random
import numpy as np
from PIL import Image
import torch
from src.experiment5_dense import starts
from src.experiment5_encoder import corrupt
from src.experiment5_temporal import Temporal,sequences
from src.experiment5_fusion import WindowFusion,design,fit,predict
from src.experiment5_uncertainty import assess


def row(i=0,local=True):
    return {'video_id':str(i),'label':i%2,'domain':'FF++','group_id':str(i//2),
        'manipulation_type':'fake' if i%2 else 'real','baseline':.7 if i%2 else .3,
        'branch_scores':[.4,.7,None,.3],'new_scores':[.5,.6,.2],
        'local':[[.3,.7,.2,.2,.5,.7,.1],[.4,.6,.3,.3,.6,.6,.2]] if local else []}


def test_phase_shift_uses_actual_bounded_regions():
    assert starts(15)!=starts(15,.5)
    assert starts(1)==[0.]
    assert all(0<=v<=13 for v in starts(15,50))


def test_corruption_is_reproducible_and_label_independent():
    pixels=np.random.default_rng(0).integers(0,256,(224,224,3),dtype='uint8');image=Image.fromarray(pixels)
    a=corrupt(image,random.Random(7));b=corrupt(image,random.Random(7))
    np.testing.assert_array_equal(np.asarray(a),np.asarray(b));assert a.size==(224,224)
    np.testing.assert_array_equal(np.asarray(image),pixels)


def test_sparse_storage_transform_matches_dense_storage():
    import io
    from src.experiment5_features import storage_pixels
    pixels=np.random.default_rng(2).integers(0,256,(224,224,3),dtype='uint8')
    stream=io.BytesIO();Image.fromarray(pixels).save(stream,format='JPEG',quality=92);stream.seek(0)
    with Image.open(stream) as image:expected=np.asarray(image.convert('RGB')).copy()
    np.testing.assert_array_equal(storage_pixels(pixels),expected)


def test_temporal_padding_does_not_change_valid_prediction():
    torch.manual_seed(0);m=Temporal().eval();x=torch.randn(2,16,512);lengths=torch.tensor([8,12]);changed=x.clone()
    changed[0,8:]=100;changed[1,12:]=-100
    with torch.no_grad():torch.testing.assert_close(m(x,lengths),m(changed,lengths))


def test_sparse_and_dense_keep_real_window_lengths():
    r={'arrays':{'dense_features':np.zeros((10,512),dtype='float32')},'dense_windows':[[1,2,3,4,5,6,7,8]]}
    x,n=sequences(r,'dense');assert x.shape==(1,16,512) and n==[8]


def test_temporal_control_never_changes_original_features():
    from src.experiment5_controls import controlled
    features=np.arange(10*512,dtype='float32').reshape(10,512)
    r={'arrays':{'dense_features':features.copy()},'dense_windows':[list(range(8))]}
    result=controlled(r,'dense','repeat_first')
    np.testing.assert_array_equal(r['arrays']['dense_features'],features)
    np.testing.assert_array_equal(result['arrays']['dense_features'][:8],np.repeat(features[:1],8,axis=0))


def test_fusion_metadata_cannot_enter_features():
    a=row();b={**a,'label':1,'domain':'other','video_id':'identity','group_id':'different'}
    for x,y in zip(design([a]),design([b])):np.testing.assert_array_equal(x,y)


def test_attention_is_clip_order_invariant():
    torch.manual_seed(1);net=WindowFusion('aligned_attention').eval();g,l,mask=design([row()]);offset=torch.tensor([.2])
    with torch.no_grad():
        net.local_head.weight.normal_();a=net(torch.tensor(g),torch.tensor(l),torch.tensor(mask),offset)[0]
        b=net(torch.tensor(g),torch.tensor(l[:,::-1].copy()),torch.tensor(mask[:,::-1].copy()),offset)[0]
    torch.testing.assert_close(a,b)


def test_missing_dense_evidence_preserves_baseline():
    net=WindowFusion('aligned_attention');g,l,mask=design([row(local=False)]);offset=torch.tensor([.7])
    z,delta=net(torch.tensor(g),torch.tensor(l),torch.tensor(mask),offset)
    torch.testing.assert_close(z,offset);assert delta.item()==0 and torch.isfinite(z).all()


def test_fusion_roundtrip_has_bounded_correction():
    torch.set_num_threads(1);rows=[row(i) for i in range(12)];model=fit(rows,{'kind':'aligned_attention','penalty':.1})
    import json
    a=predict(model,rows);b=predict(json.loads(json.dumps(model)),rows);np.testing.assert_allclose(a,b,atol=1e-7)
    from src.experiment5_common import logit
    assert np.max(np.abs(logit(a)-logit([r['baseline'] for r in rows])))<=1.500001
    raw=predict(model,rows,return_raw=True);model['calibration']={'slope':1.3,'bias':-.2}
    from src.experiment5_common import sigmoid
    np.testing.assert_allclose(predict(model,rows),sigmoid(raw*1.3-.2),atol=1e-7)


def test_abstentions_are_not_counted_as_correct():
    rows=[{'score':.51,'label':0},{'score':.9,'label':1}];r=assess(rows,.5,.3)
    assert r['uncertain']==1 and r['decided']==1 and r['coverage']==.5
    assert r['error_rate_among_decided']==0 and r['uncertain_over_all_inputs']==.5


def test_baseline_fallback_exact():
    rows=[row(i) for i in range(4)];np.testing.assert_array_equal(predict({'baseline_only':True},rows),[r['baseline'] for r in rows])


def test_display_keeps_new_branch_scores_and_adapts_retained_motion():
    from app.server import branch_display_scores
    data={'fusion':{'model_id':'experiments_v5'},'branches':{
        'spatial':{'score':.2,'adapted_score':.8,'pipeline_model_id':'experiments_v5'},
        'motion':{'score':.3,'adapted_score':.6,'reference_score':.7}}}
    branch_display_scores(data)
    assert data['branches']['spatial']['score']==.2
    assert data['branches']['motion']['score']==.6
