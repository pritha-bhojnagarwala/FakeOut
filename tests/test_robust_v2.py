import random
import pytest
import numpy as np
from PIL import Image
from src.robust_tracking import TimeTracker,continuous_windows
from src.robust_frequency import local_features,pool_scores
from src.robust_pairs import shared_processing,blend,make_pairs
from src.robust_motion_model import masked_training,supported,aggregate


def test_tracker_recovers_short_gap_but_does_not_join_long_gap():
    tracker=TimeTracker()
    assert tracker.update([(0,0,100,100)],0)==[0]
    tracker.update([],.04);tracker.update([],.08)
    assert tracker.update([(2,0,100,100)],.12)==[0]
    assert tracker.update([(2,0,100,100)],.5)==[1]


def test_windows_never_bridge_a_missing_segment():
    times=list(np.arange(0,2,.04))+list(np.arange(4,6,.04))
    rows=[{'time':float(t),'frame_index':i} for i,t in enumerate(times)]
    windows=continuous_windows(rows)
    assert len(windows)>=2
    assert all(max(np.diff([r['time'] for r in w]))<=.24 for w in windows)


def test_pair_processing_does_not_create_label_specific_compression():
    source=Image.fromarray(np.random.default_rng(2).integers(0,256,(224,224,3),dtype='uint8'))
    a,b=shared_processing([source,source],random.Random(2))
    np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
    fake=blend(source,random.Random(2))
    assert fake.size==source.size and np.any(np.asarray(source)!=np.asarray(fake))


def test_matching_cannot_cross_compression_or_split():
    real={'video_id':'r','domain':'d','compression':'c23','source_ids':['a'],'group_id':'a','split':'train','label':0}
    fake={**real,'video_id':'f','label':1,'manipulation_type':'fake'}
    samples=[{'video_id':v['video_id'],'timestamp_seconds_estimated':0} for v in (real,fake)]
    assert len(make_pairs({'videos':[real,fake],'samples':samples})[0])==1
    fake['compression']='c40'
    assert len(make_pairs({'videos':[real,fake],'samples':samples})[0])==0


def test_local_frequency_dimensions_and_window_pooling():
    x=np.random.default_rng(3).integers(0,256,(224,224,3),dtype='uint8')
    f=local_features(x)
    assert f.shape==(824,) and np.isfinite(f).all()
    owners=[{'video_id':'a'}]*4
    assert pool_scores(owners,[.1,.1,.1,.9],'mean')[0]['score']==pytest.approx(.3)
    assert pool_scores(owners,[.1,.1,.1,.9],'upper_quartile')[0]['score']==.9


def test_missing_head_training_preserves_evidence_and_ignores_labels():
    x=np.ones((12,4),dtype='float32');owners=[{'video_id':str(i),'label':i%2} for i in range(12)]
    values,rows=masked_training(x,owners)
    alternative,_=masked_training(x,[{**v,'label':1-v['label']} for v in owners])
    np.testing.assert_array_equal(values,alternative)
    assert np.isfinite(values).any(1).all() and np.isnan(values).any()
    assert len(values)==len(rows)
    assert supported(np.array([[np.nan,.4],[np.nan,np.nan]]),'available').tolist()==[True,False]


def test_partial_aggregate_works_but_all_missing_is_unavailable():
    from src.transfer_fit import fit
    owners=[{'video_id':str(i),'label':i%2,'domain':'d','manipulation_type':'fake' if i%2 else 'youtube'} for i in range(60)]
    x=np.asarray([[i%2,.2] for i in range(60)],dtype='float32')
    values,rows=masked_training(x,owners)
    model=fit('boosted_7',values,rows,minimum_leaf=5)
    model.update(keys=['a','b'],availability_policy='available')
    assert len(aggregate(model,{'a':{'0':.1},'b':{}},[owners[0]]))==1
    assert aggregate(model,{},[owners[0]])==[]
