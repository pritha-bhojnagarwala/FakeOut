"""Re-encode full development source videos before detection and tracking."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import shutil,subprocess,tempfile,time
from pathlib import Path
import cv2
import numpy as np
import torch
from .campaign6_common import ROOT,RUN,SEED,manifest,read,key,status,coverage_metrics
from .campaign6_predict import Predictor
from .full_ffpp import digest,write_json
from .robust_common import lock_config
from .transfer_common import cutoff

VARIANTS={'clean':None,'h264_360p_crf32':'scale=-2:360','blur_240p_crf38':'scale=-2:240,gblur=sigma=0.6','fps15_360p_crf32':'fps=15,scale=-2:360'}

def transcode(source,destination,variant):
    command=[shutil.which('ffmpeg'),'-hide_banner','-loglevel','error','-i',str(source),'-map','0:v:0','-an',
        '-vf',VARIANTS[variant],'-c:v','libx264','-crf','38' if '38' in variant else '32','-preset','veryfast','-pix_fmt','yuv420p','-threads','1','-y',str(destination)]
    subprocess.run(command,check=True,capture_output=True,timeout=600)

def chosen_videos():
    strata=defaultdict(list)
    for v in manifest()['videos']:
        if v['partition']=='branch_selection':strata[(v['domain'],v['label'],v['manipulation_type'])].append(v)
    chosen=[]
    for category,values in sorted(strata.items()):
        values=sorted(values,key=lambda v:key(str(SEED)+v['video_id']));chosen.extend(values[:4 if category[0]=='FF++' and category[1] else 8])
    return chosen

def main():
    out=RUN/'whole_video_stress';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    chosen=chosen_videos();lock_config(out/'protocol.json',{'videos':[v['video_id'] for v in chosen],'variants':VARIANTS,'source_sha256':digest(__file__),
        'ffmpeg_version':subprocess.check_output([shutil.which('ffmpeg'),'-version'],text=True).splitlines()[0],
        'scope':'Full source video encoded before fresh YuNet and face tracking. Fresh spatial/CLIP/temporal/residual evidence; legacy motion/frequency marked unavailable on transformed inputs. No cached clean evidence reused.',
        'selection':'Diagnostic only on branch_selection. No corruption-specific cutoff fitting or model changes.'})
    torch.set_num_threads(2);cv2.setNumThreads(1);predictor=Predictor('mps');spatial=read(RUN/'spatial/selection.json')['kind'];clip=read(RUN/'heads/clip_selection.json')['kind'];temporal=read(RUN/'temporal/selection.json')['kind']
    files=[RUN/'spatial'/spatial/'development_scores.json',RUN/'heads'/clip/'development_scores.json',RUN/'temporal'/temporal/'development_scores.json',RUN/'heads/residual/development_scores.json']
    thresholds=[]
    for p in files:thresholds.append(cutoff([r for r in read(p) if r['partition']=='branch_selection'],.05)[0])
    rows={variant:[] for variant in VARIANTS}
    for i,v in enumerate(chosen,1):
        assert digest(v['video_path'])==v['video_sha256']
        for variant in VARIANTS:
            record=out/(key(v['video_id']+variant)+'.json')
            if record.exists():result=read(record)
            else:
                with tempfile.TemporaryDirectory(dir=out) as temporary:
                    path=Path(v['video_path'])
                    if variant!='clean':
                        path=Path(temporary)/'encoded.mp4';transcode(v['video_path'],path,variant)
                    start=time.monotonic();result={'video':v,'variant':variant,**predictor.analyze(path),'seconds':time.monotonic()-start}
                    result['transformed_video_sha256']=digest(path);write_json(record,result)
            rows[variant].append(result)
        status('whole_video_detection_stress',completed=i,expected=len(chosen))
    report={}
    for variant,values in rows.items():
        report[variant]={'branches':{},'evidence':{'mean_detected_sparse_faces':float(np.mean([r['evidence']['sparse_faces'] for r in values])),
            'mean_dense_faces':float(np.mean([r['evidence']['dense_faces'] for r in values])),
            'videos_with_contiguous_dense_track':sum(r['evidence']['contiguous_windows']>0 for r in values),'videos_with_no_face_evidence':sum(r['evidence']['sparse_faces']==0 and r['evidence']['dense_faces']==0 for r in values)}}
        for i,name in enumerate(('spatial','clip','temporal','residual')):
            scored=[{**r['video'],'score':r['branch_scores'][i]} for r in values if r['branch_scores'][i] is not None]
            report[variant]['branches'][name]=coverage_metrics(scored,chosen,thresholds[i])
    write_json(out/'report.json',{'variants':report,'thresholds':thresholds,'thresholds_from_clean_branch_selection':True,'no_corruption_based_model_choice':True})
    write_json(out/'complete.json',{'state':'complete','report_sha256':digest(out/'report.json')})

if __name__=='__main__':main()
