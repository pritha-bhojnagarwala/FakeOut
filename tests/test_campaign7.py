import unittest
from collections import defaultdict
import numpy as np
import torch
from src.campaign7_clips import similarity,longest_valid,pack,unpack,encode,REFERENCE
from src.campaign7_mouth import eligible,MouthHead
from src.campaign7_video import symmetric_bernoulli_kl
from src.campaign7_fusion import predict,logit,cut_and_checks
from src.campaign7_common import manifest

class Campaign7Tests(unittest.TestCase):
    def test_registration_recovers_similarity_without_lip_landmarks(self):
        angle=.2;rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        points=REFERENCE@rotation.T*1.3+[10,-8];m=similarity(points)
        np.testing.assert_allclose(points@m[:,:2].T+m[:,2],REFERENCE,atol=2e-5)
        with self.assertRaises(ValueError):similarity(np.ones((3,2)))
    def test_gaps_are_not_joined_into_valid_window(self):
        self.assertEqual(longest_valid(list(range(15)),[True]*7+[False]+[True]*7),[])
        self.assertEqual(longest_valid(list(range(17)),[True]*8+[False]+[True]*8),list(range(8)))
    def test_jpeg_offset_roundtrip_preserves_missing_slot(self):
        pixels=np.full((224,224,3),120,np.uint8);blob,offset=pack([encode(pixels),b'',encode(pixels)])
        arrays={'raw_jpeg':blob,'raw_offsets':offset};self.assertEqual(len(unpack(arrays,'raw',[0,2])),2)
        with self.assertRaises(AssertionError):unpack(arrays,'raw',[1])
    def test_native_fps_gate_and_missing_observation(self):
        w={'start_seconds':0.,'end_seconds':1.12,'samples':29,'primary_track':True}
        self.assertTrue(eligible(w,25.));self.assertTrue(eligible(w,30.));self.assertFalse(eligible(w,15.))
        self.assertFalse(eligible({**w,'samples':28},25.));self.assertFalse(eligible({**w,'primary_track':False},25.))
    def test_consistency_is_symmetric_nonnegative_and_differentiable(self):
        a=torch.tensor([-20.,0.,20.],requires_grad=True);b=torch.tensor([20.,0.,-20.]);v=symmetric_bernoulli_kl(a,b)
        self.assertTrue(torch.all(v>=0));torch.testing.assert_close(v,symmetric_bernoulli_kl(b,a));torch.testing.assert_close(symmetric_bernoulli_kl(a,a),torch.zeros(3))
        v.sum().backward();self.assertTrue(torch.isfinite(a.grad).all())
    def test_pooled_control_is_order_invariant(self):
        torch.manual_seed(1);x=torch.randn(2,29,512);m=MouthHead('pooled').eval()
        torch.testing.assert_close(m(x),m(x.flip(1)),atol=1e-6,rtol=1e-6)
        t=MouthHead('tcn').eval();self.assertGreater(float((t(x)-t(x.flip(1))).detach().abs().max()),1e-7)
    def test_missing_evidence_keeps_exact_baseline_even_endpoints(self):
        rows=[{'baseline':p,'extra_scores':{'new':None}} for p in (0.,.2,1.)];packet={'names':['new'],'coefficient':[3.]*5,'maximum_correction':1.}
        np.testing.assert_array_equal(predict(packet,rows),[0.,.2,1.]);np.testing.assert_array_equal(predict({'baseline_only':True},rows),[0.,.2,1.])
    def test_correction_bound_and_no_label_domain_dependence(self):
        row={'baseline':.4,'extra_scores':{'new':.99}};packet={'names':['new'],'coefficient':[3.]*5,'maximum_correction':.5}
        p=predict(packet,[row])[0];self.assertLessEqual(abs(logit(p)-logit(.4)),.5000001)
        self.assertEqual(p,predict(packet,[{**row,'label':1,'domain':'invented'}])[0])
    def test_genuine_only_dataset_can_block_false_alarm_regression(self):
        calibration=[]
        for domain in ('FF++','Celeb-DF','LAV-DF'):
            for label in ((0,) if domain=='LAV-DF' else (0,1)):
                for i in range(22):
                    calibration.append({'video_id':f'{domain}-{label}-{i}','domain':domain,'label':label,'manipulation_type':'fake' if label else 'real',
                        'baseline':.9 if label else .1,'extra_scores':{'new':.5}})
        secondary=[{**r,'baseline':.45 if r['domain']=='LAV-DF' else r['baseline']} for r in calibration]
        packet={'names':['new'],'coefficient':[4.,0.,0.,0.,0.],'maximum_correction':1.}
        cut,checks,summary=cut_and_checks(packet,calibration,secondary,.5)
        self.assertEqual(cut,.5);self.assertTrue(checks['LAV-DF_genuine_false_alarm_retained'])
        self.assertFalse(checks['LAV-DF_secondary_genuine_false_alarm_retained'])
        self.assertEqual(summary['secondary']['by_domain']['FF++']['balanced_accuracy'],1.)

    def test_repaired_roles_keep_linked_groups_together(self):
        videos=manifest()['videos'];mapping=defaultdict(set)
        for v in videos:
            self.assertNotEqual(v['split'],'test')
            if v['partition']!='excluded_identity':mapping[v['identity_component']].add(v['partition'])
            if v['partition']=='train':self.assertEqual(v['split'],'train')
        self.assertTrue(all(len(v)==1 for v in mapping.values()))
        cal=[v for v in videos if v['partition']=='calibration' and v['domain']=='Celeb-DF'];self.assertTrue(all(sum(v['label']==y for v in cal)>=20 for y in (0,1)))

if __name__=='__main__':unittest.main()
