"""Hardware-only choice and gradient invariants, before any video-model fitting."""
import io,time
import numpy as np
import torch
from PIL import Image
from .campaign7_common import ROOT,RUN,read
from .campaign7_video import VideoModel,symmetric_bernoulli_kl
from .experiment5_dense import read_images
from .spatial_data import image_transform
from .full_ffpp import write_json,digest

def main():
    assert torch.backends.mps.is_available();torch.set_num_threads(2);device=torch.device('mps');model=VideoModel(RUN/'warmup/best.pt').to(device)
    v=next(v for v in read(ROOT/'runs/improve_v4/manifest.json')['videos'] if v['split']=='train' and v['label']==0);images,r=read_images(v);x=torch.stack([image_transform()(Image.fromarray(p)) for p in images[:16]]).to(device)
    prefix=model.prefix(x);a=prefix.half().cpu().numpy();buf=io.BytesIO();np.savez_compressed(buf,features=a);ratio=len(buf.getvalue())/a.nbytes;bench=[]
    for batch in (2,4,8):
        model.zero_grad(set_to_none=True);z=prefix[None].expand(batch,-1,-1,-1,-1).clone();lengths=torch.full((batch,),16);target=torch.arange(batch,device=device,dtype=torch.float32)%2
        start=time.monotonic();model.train();loss=torch.nn.functional.binary_cross_entropy_with_logits(model(z,lengths),target);loss.backward();torch.mps.synchronize();elapsed=time.monotonic()-start
        assert model.image.encoder.layer4[0].conv1.weight.grad is None
        assert torch.isfinite(model.image.encoder.layer4[1].conv1.weight.grad).all() and torch.isfinite(model.temporal.gru.weight_ih_l0.grad).all()
        bench.append({'batch_windows':batch,'seconds':elapsed,'windows_per_second':batch/elapsed,'allocated_bytes':torch.mps.current_allocated_memory()})
    for spatial_turn in (True,False):
        model.zero_grad(set_to_none=True)
        for p in model.image.encoder.layer4[1].parameters():p.requires_grad_(spatial_turn)
        for p in model.temporal.parameters():p.requires_grad_(not spatial_turn)
        loss=model(prefix[None].expand(2,-1,-1,-1,-1).clone(),torch.tensor([16,16])).square().mean();loss.backward()
        assert (model.image.encoder.layer4[1].conv1.weight.grad is not None)==spatial_turn
        assert (model.temporal.gru.weight_ih_l0.grad is not None)==(not spatial_turn)
    a=torch.tensor([-20.,0.,20.],device=device,requires_grad=True);b=-a;kl=symmetric_bernoulli_kl(a,b);assert torch.isfinite(kl).all() and (kl>=0).all();kl.mean().backward()
    best=max(bench,key=lambda x:x['windows_per_second']);(RUN/'video').mkdir(exist_ok=True)
    write_json(RUN/'video/resource_lock.json',{'batch_windows':best['batch_windows'],'benchmark':bench,'prefix_zip_ratio':ratio,'encoder_gradient_block':'layer4.1','prefix_shape':[512,7,7],
        'source_sha256':digest(__file__),'resource_supplement_before_video_fitting':True,'hardware_choice_uses_no_accuracy_or_holdout_labels':True,
        'storage':'float16 frozen warmup activations through layer4.0; identical half/float round-trip at runtime. Derived raw cache removed after raw fits; aligned/degraded after their fits.'})
    write_json(RUN/'video_preflight.json',{'passed':True,'native_joint_encoder_and_gru_backward':True,'alternating_gradient_routing':True,'symmetric_kl_finite_nonnegative':True,'prefix_shape':list(prefix.shape),'prefix_zip_ratio':ratio,'batch_windows':best['batch_windows']})
    print('PASS video training preflight',best,'compression',ratio,flush=True)

if __name__=='__main__':main()
