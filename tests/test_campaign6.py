import unittest
import numpy as np
import torch
from src.campaign6_prepare import Union
from src.campaign6_features import residual_maps
from src.campaign6_heads import logistic_scores
from src.campaign6_temporal import Temporal,contrastive
from src.campaign6_fusion import design,fit,predict
from src.transfer_common import cutoff
from src.campaign6_predict import Predictor
from src.campaign6_heads import Residual
from src.spatial_data import image_transform

class CampaignChecks(unittest.TestCase):
    def test_source_identity_links_are_transitive(self):
        u=Union(['a','b','c']);u.join('b','c');u.join('a','b');self.assertEqual(u.find('a'),u.find('c'))
    def test_local_residual_maps_are_finite_and_ignore_constant_image(self):
        a=residual_maps(np.full((224,224,3),127,dtype='uint8'))
        self.assertEqual(a.shape,(4,4,32,32));self.assertTrue(np.isfinite(a).all());self.assertLess(np.abs(a).max(),1e-5)
    def test_frequency_feature_retains_local_structure(self):
        x=np.full((224,224,3),127,dtype='uint8');x[:112:2,:112]=255
        a=residual_maps(x);self.assertGreater(np.abs(a[0]).mean(),np.abs(a[-1]).mean()+.001)
    def test_fpr_cutoff_handles_ties_and_small_genuine_sample(self):
        rows=[{'domain':'a','label':0,'score':.7} for _ in range(14)]+[{'domain':'a','label':1,'score':.9}]
        cut,_=cutoff(rows,.05);self.assertGreater(cut,.7);self.assertEqual(sum(r['score']>=cut for r in rows if not r['label']),0)
    def test_delta_only_static_sequences_do_not_encode_appearance(self):
        torch.manual_seed(1);net=Temporal('delta_only').eval();a=torch.randn(2,1,512).expand(-1,16,-1).clone()
        with torch.no_grad():p=net(a,torch.tensor([16,16]))
        torch.testing.assert_close(p[0],p[1])
    def test_temporal_padding_cannot_change_valid_output(self):
        torch.manual_seed(2);a=torch.randn(2,16,512);b=a.clone();b[:,8:]=torch.randn_like(b[:,8:])*100
        for kind in ('appearance','delta_only','joint_contrastive'):
            net=Temporal(kind).eval()
            with torch.no_grad():torch.testing.assert_close(net(a,torch.tensor([8,8])),net(b,torch.tensor([8,8])))
    def test_contrastive_same_video_negatives_masked_and_backward_finite(self):
        a=torch.randn(4,64,requires_grad=True);b=torch.randn(4,64,requires_grad=True);loss=contrastive(torch.nn.functional.normalize(a,dim=-1),torch.nn.functional.normalize(b,dim=-1),torch.tensor([0,0,1,2]));loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(a.grad).all())
    def test_clip_probe_ignores_identity_and_domain_metadata(self):
        packet={'coefficient':[1.]*512,'intercept':0.};a={'video':{'video_id':'a','identity_component':'secret','domain':'x'},'arrays':{'clip':np.zeros((2,512))}}
        b={'video':{'video_id':'b','identity_component':'changed','domain':'y'},'arrays':a['arrays']}
        self.assertEqual(logistic_scores(packet,[a])[0]['score'],logistic_scores(packet,[b])[0]['score'])
    def test_fusion_mask_is_explicit_and_omitted_frequency_cannot_affect_score(self):
        a={'branch_scores':[.1,.2,.3,None,.9,.8]};b={'branch_scores':[.1,.2,.3,.99,.01,.01]}
        np.testing.assert_array_equal(design([a],[0,1,2]),design([b],[0,1,2]))
        p=design([a],[0,1,2,3]);self.assertEqual(p[0,3],0);self.assertEqual(p[0,7],0)
    def test_fusion_saved_numpy_prediction_matches_fit_and_is_monotone(self):
        rows=[]
        for i in range(40):
            y=i%2;rows.append({'video_id':str(i),'label':y,'domain':'d','manipulation_type':'fake' if y else 'real','branch_scores':[.8 if y else .2,.5,.5,None,None,None]})
        packet=fit(rows,{'family':'test','indices':[0,1,2],'penalty':.1});p=predict(packet,rows)
        self.assertTrue(np.isfinite(p).all());self.assertGreater(p[1],p[0]);self.assertTrue(all(x>=0 for x in packet['coefficient'][:3]))
    def test_batched_runtime_preserves_per_video_outputs_and_missing_inputs(self):
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__();self.classifier=torch.nn.Linear(512,1)
            def encode(self,x):return x.mean((1,2,3))[:,None].expand(-1,512)
            def forward(self,x):return self.classifier(self.encode(x)).squeeze(-1)
        class Clip(torch.nn.Module):
            def forward(self,x):return x.mean((1,2,3))[:,None].expand(-1,512)
        torch.manual_seed(9);p=Predictor.__new__(Predictor);p.device=torch.device('cpu');p.encoder=Encoder().eval();p.clip=Clip().eval();p.clip_transform=image_transform();p.transform=image_transform()
        p.clip_kind='linear';p.clip_head={'coefficient':[.01]*512,'intercept':.1};p.temporal=Temporal('appearance').eval();p.residual=Residual().eval();p.fusion={'config':{'indices':[0,1,2,3]},'coefficient':[.5]*4+[0.]*4,'intercept':0.,'threshold':.5}
        rng=np.random.default_rng(8);images=[rng.integers(0,256,(224,224,3),dtype='uint8') for _ in range(8)]
        dense={'images':[(im,None) for im in images],'windows':[list(range(8))],'frames':[{'frame_index':i} for i in range(8)],'attempted':8};empty={'images':[],'windows':[],'frames':[],'attempted':0}
        items=[{'decoded':(dense,{'pixels':images[:3]})},{'decoded':(empty,{'pixels':[]})}]
        actual=p.analyze_many(items);expected,_=p.evidence(images[:3],dense)
        np.testing.assert_allclose(actual[0]['branch_scores'][:4],expected,atol=1e-5,rtol=1e-5)
        self.assertEqual(actual[0]['evidence']['sparse_faces'],3);self.assertIsNone(actual[1]['score']);self.assertTrue(all(x is None for x in actual[1]['branch_scores']))

if __name__=='__main__':unittest.main()
