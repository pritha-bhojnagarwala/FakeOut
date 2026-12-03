"""Controlled clean/JPEG/resize/H264 face-crop stress comparison for encoders."""
from collections import defaultdict
import io,json,random,shutil,subprocess,tempfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageFilter
import torch
from .experiment5_common import ROOT,RUN,ENCODER,SEED,initialize,status
from .experiment5_encoder import limited
from .spatial import load_checkpoint
from .spatial_data import image_transform
from .transfer_common import metrics,selection_loss
from .full_ffpp import digest,write_json
from .robust_common import lock_config
from .select_improvement_branches import calibrated
from .train_fusion import calibrate,threshold


def variants(images,ffmpeg):
    out={'clean':images,'resize_blur':[im.resize((112,112),Image.Resampling.BILINEAR).resize((224,224),Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(.6)) for im in images]}
    jpeg=[]
    for im in images:
        b=io.BytesIO();im.save(b,format='JPEG',quality=45);b.seek(0)
        with Image.open(b) as restored:jpeg.append(restored.convert('RGB'))
    out['jpeg45']=jpeg
    with tempfile.TemporaryDirectory(dir=RUN) as folder:
        path=Path(folder)/'clip.mp4';payload=b''.join(np.asarray(im,dtype='uint8').tobytes() for im in images)
        subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','224x224','-r','8','-i','pipe:0',
            '-an','-c:v','libx264','-crf','35','-preset','ultrafast','-pix_fmt','yuv420p','-threads','1',str(path)],input=payload,check=True,capture_output=True)
        cap=cv2.VideoCapture(str(path));frames=[]
        try:
            while True:
                ok,frame=cap.read()
                if not ok:break
                frames.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
        finally:cap.release()
        assert len(frames)==len(images);out['h264_crf35']=frames
    return out


def main():
    m=initialize();out=RUN/'stress';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    ffmpeg=shutil.which('ffmpeg');assert ffmpeg,'ffmpeg is required for the actual H264 stress test'
    cv2.setNumThreads(1);torch.set_num_threads(2);device=torch.device('mps');transform=image_transform()
    videos={v['video_id']:v for v in m['videos']};strata=defaultdict(list);rng=random.Random(SEED)
    for v in m['videos']:
        if v['partition']=='branch_selection':strata[(v['domain'],v['label'],v['manipulation_type'])].append(v)
    chosen=[]
    for values in strata.values():rng.shuffle(values);chosen.extend(values[:20])
    # Clean calibrations come from the full branch-selection partition, not from corrupted inputs.
    models={};calibrations={};all_samples=defaultdict(list);clean_full={}
    for s in m['samples']:all_samples[s['video_id']].append(s)
    for name,path in [('parent',ENCODER),('adapted',RUN/'encoders/adapted/best.pt'),('corruption',RUN/'encoders/corruption/best.pt')]:
        models[name]=load_checkpoint(path,device)[0]
        if name=='parent':
            from .experiment5_encoder import score
            rows=score(models[name],limited([s for s in m['samples'] if videos[s['video_id']]['partition']=='branch_selection'],8),videos,device)
        else:rows=[r for r in json.loads((RUN/'encoders'/name/'validation_scores.json').read_text()) if r['partition']=='branch_selection']
        from .experiment5_common import logit
        cal=calibrate(logit([r['score'] for r in rows]),rows);clean=[{**r,'score':float(p)} for r,p in zip(rows,calibrated([r['score'] for r in rows],cal),strict=True)]
        calibrations[name]={'calibration':cal,'threshold':threshold(clean)}
        clean_full[name]={'metrics':metrics(clean,calibrations[name]['threshold']),'loss':selection_loss(clean)}
    lock_config(out/'protocol.json',{'source_sha256':digest(__file__),'videos':[v['video_id'] for v in chosen],
        'scope':'Face-crop stress only; H264 encoding occurs after face cropping, not before detection. No full-video robustness claim.',
        'selection_rule':'Diagnostic branch-selection stress; no test inputs or test-based promotion.'})
    rows={name:{variant:[] for variant in ('clean','resize_blur','jpeg45','h264_crf35')} for name in models}
    for i,v in enumerate(chosen,1):
        samples=limited(all_samples[v['video_id']],4);images=[]
        for s in samples:
            with Image.open(ROOT/s['crop_path']) as im:images.append(im.convert('RGB'))
        if not images:continue
        for variant,ims in variants(images,ffmpeg).items():
            x=torch.stack([transform(im) for im in ims]).to(device)
            with torch.inference_mode():
                for name,model in models.items():
                    p=float(model(x).sigmoid().mean().cpu());p=float(calibrated([p],calibrations[name]['calibration'])[0])
                    rows[name][variant].append({**v,'score':p})
        if i%20==0:status('encoder_stress',completed=i,expected=len(chosen))
    report={name:{variant:{'metrics':metrics(values,calibrations[name]['threshold']),'loss':selection_loss(values),'covered':len(values)} for variant,values in variants_.items()} for name,variants_ in rows.items()}
    # Encoder choice considers robustness without allowing a large clean-data regression.
    combined={name:.75*clean_full[name]['loss']+.25*max(v['loss'] for v in report[name].values()) for name in models}
    eligible=['parent']
    for name in ('adapted','corruption'):
        retained=all(clean_full[name]['metrics']['by_domain'][d]['balanced_accuracy']>=clean_full['parent']['metrics']['by_domain'][d]['balanced_accuracy']-.02 for d in ('FF++','Celeb-DF'))
        if retained and combined[name]<combined['parent']*.99:eligible.append(name)
    selected=min(eligible,key=combined.get);path=ENCODER if selected=='parent' else RUN/'encoders'/selected/'best.pt'
    report={'stress':report,'full_clean_selection':clean_full,'combined_losses':combined,'eligible':eligible,'selected_encoder':selected}
    write_json(out/'report.json',report)
    selection=RUN/'encoders/selection.json';clean_selection=RUN/'encoders/clean_selection.json'
    if not clean_selection.exists():clean_selection.write_text(selection.read_text())
    write_json(selection,{'selected':selected,'path':str(path.relative_to(ROOT)),'sha256':digest(path),
        'selection_losses':combined,'stress_report_sha256':digest(out/'report.json'),
        'rule':'75% full clean selection BCE + 25% worst crop-stress BCE; FF++/CDF clean BA retained within 2pp; new encoder needs 1% lower objective.'})
    write_json(out/'complete.json',{'state':'complete','report_sha256':digest(out/'report.json'),'test_used':False})


if __name__=='__main__':main()
