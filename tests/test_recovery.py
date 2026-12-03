import math
from src.motion_fallback import route,rows,describe


def test_fallback_preserves_even_low_confidence_primary_decisions():
    cutoffs={'primary':.45,'fallback':.88}
    for score in (0,.44,.45,.46,1):
        r=route(score,1-score,cutoffs)
        assert r['route']=='primary' and r['flagged']==(score>=.45)


def test_fallback_uses_its_own_cutoff_and_abstains_without_evidence():
    cuts={'primary':.45,'fallback':.88}
    assert route(None,.87,cuts)['flagged'] is False
    assert route(float('nan'),.9,cuts)['flagged'] is True
    assert route(None,None,cuts)['route']=='unavailable'


def test_coverage_is_not_counted_as_detection_success():
    videos=[{'video_id':'a','label':0},{'video_id':'b','label':1},{'video_id':'c','label':1}]
    result=describe(rows(videos,{'a':.1},{'b':.2},{'primary':.45,'fallback':.88}))['overall']
    assert result['expected']==3 and result['covered']==2
    assert result['recall']==0 and result['fake_unavailable']==1
    assert result['roc_auc'] is None


def test_bursts_are_short_disjoint_and_span_the_video():
    from src.recovery_features import burst_indices
    assert burst_indices(0)==[]
    for count in (3,7,8,16,24,80):
        bursts=burst_indices(count)
        assert 1<=len(bursts)<=3
        flattened=[i for w in bursts for i in w]
        assert len(flattened)==len(set(flattened))
        assert all(1<=len(w)<=8 and all(b-a==1 for a,b in zip(w,w[1:])) for w in bursts)
        assert max(flattened)<count
