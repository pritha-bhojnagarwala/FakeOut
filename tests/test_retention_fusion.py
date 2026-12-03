"""Version-retaining fusion counts branches and preserves score decomposition."""
import numpy as np
import torch
from src.retention_fusion import design,predict
from src.train_retention_fusion import Gate


def test_two_versions_of_one_branch_are_not_two_independent_branches():
    row={'original_scores':[.8,None,None,None],'branch_scores':[.7,None,None,None],'quality':[.2]*6,'window_summaries':[0.]*9}
    f,z,mask=design([row]);torch.manual_seed(3);member=Gate(0,f.shape[1]).export()
    p,w,group,count,raw,experts=predict({'members':[member],'uses_quality':False},[row])
    assert count[0]==1 and np.all(w[0,1:]==0)
    np.testing.assert_allclose(w.sum(1),1)


def test_numpy_matches_torch_and_group_scores_explain_weighted_logit():
    rows=[{'original_scores':[.2,.8,.3,.9],'branch_scores':[.1,.7,None,.8],'quality':[.2]*6,'window_summaries':[.2]*9}]
    f,z,mask=design(rows,True);torch.manual_seed(4);model=Gate(4,f.shape[1]);model.eval();member=model.export()
    with torch.inference_mode():expected=model(torch.tensor(f,dtype=torch.float32),torch.tensor(z,dtype=torch.float32),torch.tensor(mask)).sigmoid().numpy()
    p,w,group,count,raw,expert=predict({'members':[member],'uses_quality':True},rows)
    np.testing.assert_allclose(p,expected,atol=1e-6)
    logits=np.log(group/(1-group));np.testing.assert_allclose(member['bias']+(w*logits).sum(1),raw,atol=1e-6)
    assert expert[0,5]==0 and count[0]==4
