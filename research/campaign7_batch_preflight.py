"""Native batching parity on completed development crops while prep continues."""
import numpy as np
import torch
from .campaign7_common import ROOT,RUN,manifest,read,key
from .campaign7_predict import Predictor
from .campaign7_video import VideoModel
from .campaign7_mouth import MouthHead,choose_clips
from .campaign7_mouth_pretrained import SpeechTemporal
from .mouth_speech import load_encoder
from .spatial_data import image_transform
from .experiment5_dense import read_images
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json


def main():
    torch.set_num_threads(2);torch.manual_seed(17);device=torch.device('mps');p=Predictor.__new__(Predictor);p.device=device;p.transform=image_transform();p.legacy_encoder=None
    p.models={k:VideoModel(RUN/'warmup/best.pt').to(device).eval() for k in ('frozen','joint_aligned')}
    p.mouth_models={k:(SpeechTemporal() if k=='pretrained_tcn' else MouthHead(k)).to(device).eval() for k in ('pooled','tcn','pretrained_tcn')}
    p.mouth_encoder=load_encoder('cpu');p.mouth_encoder.tcn=torch.nn.Identity();p.mouth_encoder=p.mouth_encoder.to(device).eval()
    master={v['video_id']:v for v in read(ROOT/'runs/improve_v4/manifest.json')['videos']};inputs=[];chosen=[]
    for label in (0,1):
        v=next(v for v in manifest()['videos'] if v['partition']=='calibration' and v['label']==label and (RUN/'clips'/(key(v['video_id'])+'.json')).exists() and read(RUN/'clips'/(key(v['video_id'])+'.json'))['windows'] and read(RUN/'mouth/features'/(key(v['video_id'])+'.json'))['windows'])
        pixels,raw=read_images(master[v['video_id']]);raw['images']=[(image,None) for image in pixels];meta=read(RUN/'clips'/(key(v['video_id'])+'.json'))
        with np.load(RUN/'clips'/(key(v['video_id'])+'.npz'),allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
        record=read(ROOT/'runs/robust_v2/features'/(digest_text(v['video_id'])+'.json'));native=read(RUN/'mouth/features'/(key(v['video_id'])+'.json'))['native_fps']
        with np.load(record['arrays_path'],allow_pickle=False) as a:ids,clips=choose_clips(record,a,native)
        inputs.append({'raw':raw,'arrays':arrays,'meta':meta,'mouth_clips':clips,'mouth_windows':[]});chosen.append(v['video_id'])
    d=inputs[0];inputs.append({**d,'raw':{**d['raw'],'images':[],'windows':[]},'meta':{**d['meta'],'frames':[],'raw_windows':[],'windows':[],'registration_valid':[]},'mouth_clips':[]})
    serial=[p.analyze(decoded=d) for d in inputs];batch=p.analyze_many(inputs)
    for a,b in zip(serial,batch,strict=True):
        assert a['evidence']==b['evidence']
        for name,value in a['extra_scores'].items():
            actual=b['extra_scores'][name];assert (value is None)==(actual is None)
            if value is not None:np.testing.assert_allclose(value,actual,atol=.003,rtol=.003,err_msg=name)
    assert all(v is None for v in batch[-1]['extra_scores'].values())
    write_json(RUN/'batch_preflight.json',{'passed':True,'development_inputs':chosen,'missing_owner_control':True,'new_cnn_and_all_mouth_architectures':True,'mps_serial_batch_parity':True,'source_sha256':digest(ROOT/'src/campaign7_predict.py')})
    print('PASS batched and serial MPS predictions, including missing-owner control',flush=True)

if __name__=='__main__':main()
