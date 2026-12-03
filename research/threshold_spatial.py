"""Select video thresholds on validation, lock settings, then evaluate fresh data."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .spatial import load_checkpoint, choose_device
from .spatial_data import FaceCropDataset, validate_manifest
from .train_spatial import binary_metrics
from .finetune_spatial import cache_prefix

RULE = 'Maximize validation video accuracy; ties: fewer false positives, closest threshold to 0.5, lower threshold.'
MODEL_RULE = 'Validation accuracy, then fewer false positives, then higher validation ROC-AUC, then simpler frozen baseline.'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose_threshold(rows):
    if not rows or len({r['video_id'] for r in rows}) != len(rows):
        raise ValueError('Need nonempty unique validation video rows')
    labels = np.array([r['label'] for r in rows])
    scores = np.array([r['score'] for r in rows],dtype=float)
    if set(labels.tolist()) != {0,1} or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
        raise ValueError('Validation needs both binary classes and finite scores in [0,1]')
    if any(r['crops']<3 for r in rows):
        raise ValueError('Threshold selection requires at least three valid frames per video')
    unique = np.unique(scores)
    candidates = sorted(set([0.,.5,1.]+((unique[:-1]+unique[1:])/2).tolist()))
    grid = []
    for threshold in candidates:
        metrics = binary_metrics(labels,scores,threshold)
        fp = metrics['confusion_matrix_true_rows_predicted_columns_0_1'][0][1]
        grid.append({'threshold':threshold,'metrics':metrics,'false_positives':fp})
    selected = min(grid,key=lambda r:(-r['metrics']['accuracy'],r['false_positives'],abs(r['threshold']-.5),r['threshold']))
    return selected,grid


def select(args):
    output = args.output.resolve()
    if output.exists():raise FileExistsError('Choose a new threshold-selection directory')
    reservation_path = args.reservation.resolve()
    reservation = json.loads(reservation_path.read_text())
    if reservation['expected_videos'] != 80:raise ValueError('Unexpected final reservation')
    configs = [('frozen_baseline',args.baseline_run),('layer4_finetuned',args.finetuned_run)]
    reports = {name:json.loads((folder/'report.json').read_text()) for name,folder in configs}
    rows = {name:reports[name]['evaluation']['val']['videos'] for name,_ in configs}
    reference = {r['video_id']:r['label'] for r in rows['frozen_baseline']}
    if any({r['video_id']:r['label'] for r in value}!=reference for value in rows.values()):
        raise ValueError('Validation cohorts or labels differ')
    digests = {reports[name]['config']['manifest_sha256'] for name,_ in configs}
    if len(digests)!=1:raise ValueError('Training dataset manifests differ')
    output.mkdir(parents=True)
    models,grids = {},{}
    for name,folder in configs:
        selected,grid = choose_threshold(rows[name]);grids[name]=grid
        original = folder/'best.pt'
        checkpoint = torch.load(original,map_location='cpu',weights_only=True)
        if checkpoint['pilot_training_only']:raise ValueError('Cannot tune a training-only pilot for final evaluation')
        if checkpoint['config']['manifest_sha256'] not in digests:raise ValueError('Checkpoint dataset mismatch')
        original_state = {k:v.clone() for k,v in checkpoint['model_state_dict'].items()}
        checkpoint.pop('optimizer_state_dict',None)
        checkpoint['decision_threshold'] = selected['threshold']
        checkpoint['threshold_selection'] = {'scope':'validation_video_only','rule':RULE,'validation_videos':len(rows[name]),
                                           'validation_report_sha256':sha(folder/'report.json'),
                                           'original_checkpoint_sha256':sha(original)}
        path = output/(name+'_thresholded.pt')
        torch.save(checkpoint,path)
        reloaded = torch.load(path,map_location='cpu',weights_only=True)
        assert all(torch.equal(value,reloaded['model_state_dict'][key]) for key,value in original_state.items())
        models[name]={'checkpoint_file':path.name,'checkpoint_sha256':sha(path),
                      'original_checkpoint_sha256':sha(original),'architecture':checkpoint['architecture'],
                      'threshold':selected['threshold'],'validation_metrics':selected['metrics'],
                      'validation_at_0_5':binary_metrics([r['label'] for r in rows[name]],[r['score'] for r in rows[name]],.5),
                      'validation_predictions':rows[name],'settings':checkpoint['detector']}
        print(name,'threshold:',selected['threshold'],'validation:',selected['metrics'],flush=True)
    preferred = min(models,key=lambda name:(-models[name]['validation_metrics']['accuracy'],
                    models[name]['validation_metrics']['confusion_matrix_true_rows_predicted_columns_0_1'][0][1],
                    -models[name]['validation_metrics']['roc_auc'],name!='frozen_baseline'))
    lock = {'schema_version':1,'status':'settings_locked_before_fresh_images_downloaded',
            'threshold_rule':RULE,'model_rule':MODEL_RULE,'preferred_model_by_validation':preferred,
            'prior_manifest_sha256':next(iter(digests)),'reservation_sha256':sha(reservation_path),
            'reservation_source_pairs':reservation['source_pairs'],'reservation_excluded_sources':reservation['excluded_source_ids'],
            'expected_final_videos':reservation['expected_videos'],'minimum_valid_frames':3,
            'fixed_0_5_reference_will_also_be_reported':True,'bootstrap_resamples':2000,'bootstrap_seed':42,
            'models':models,'selection_source_sha256':sha(__file__),
            'note':'Thresholds select an operating point; scores remain uncalibrated. Final results will not be used for retuning.'}
    path = output/'locked_selection.json'
    path.write_text(json.dumps(lock,indent=2,allow_nan=False)+'\n')
    (output/'locked_selection.sha256').write_text(sha(path)+'\n')
    (output/'validation_threshold_grid.json').write_text(json.dumps(grids,indent=2)+'\n')
    print('LOCKED:',path,'preferred model:',preferred,flush=True)


def aggregate_rows(dataset,scores,threshold,min_frames):
    grouped=defaultdict(list)
    for sample,score in zip(dataset.samples,scores,strict=True):grouped[sample['video_id']].append(float(score))
    rows=[]
    for video in dataset.manifest['videos']:
        values=grouped[video['video_id']]
        available=len(values)>=min_frames
        score=float(np.mean(values)) if values else None
        rows.append({'video_id':video['video_id'],'label':video['label'],'group_id':video['group_id'],
                     'valid_frames':len(values),'score':score,'status':'classified' if available else 'inconclusive',
                     'prediction':int(score>=threshold) if available else None})
    return rows


def video_metrics(rows,threshold):
    available=[r for r in rows if r['status']=='classified']
    metrics=binary_metrics([r['label'] for r in available],[r['score'] for r in available],threshold)
    metrics.update(total_input_videos=len(rows),classified_videos=len(available),
                   coverage=len(available)/len(rows),
                   correct_fraction_of_all_inputs=sum(r['prediction']==r['label'] for r in available)/len(rows))
    return metrics


def bootstrap(rows_by_model,models,resamples,seed):
    names=list(models)
    groups=sorted({r['group_id'] for r in rows_by_model[names[0]]})
    grouped={name:defaultdict(list) for name in names}
    for name in names:
        for r in rows_by_model[name]:
            if r['status']=='classified':grouped[name][r['group_id']].append(r)
    rng=np.random.default_rng(seed)
    samples={name:{'accuracy':[],'roc_auc':[]} for name in names}
    differences=[]
    for _ in range(resamples):
        selected=rng.choice(groups,len(groups),replace=True)
        acc={}
        for name in names:
            rows=[r for group in selected for r in grouped[name][group]]
            if not rows:continue
            metrics=binary_metrics([r['label'] for r in rows],[r['score'] for r in rows],models[name]['threshold'])
            samples[name]['accuracy'].append(metrics['accuracy']);acc[name]=metrics['accuracy']
            if metrics['roc_auc'] is not None:samples[name]['roc_auc'].append(metrics['roc_auc'])
        if len(acc)==2:differences.append(acc['layer4_finetuned']-acc['frozen_baseline'])
    return {'models':{name:{key:np.quantile(values,[.025,.975]).tolist() if values else None for key,values in data.items()}
                      for name,data in samples.items()},
            'paired_accuracy_difference_finetuned_minus_frozen':np.quantile(differences,[.025,.975]).tolist() if differences else None,
            'source_group_clusters':len(groups),'resamples':resamples,'seed':seed,
            'note':'Approximate paired source-group bootstrap intervals for this selected subset, not universal performance guarantees.'}


def evaluate(args):
    selection=args.selection.resolve();folder=selection.parent
    if sha(selection)!=(folder/'locked_selection.sha256').read_text().strip():raise ValueError('Selection lock changed')
    if (folder/'final_evaluation.json').exists():raise FileExistsError('Final results already exist; do not rerun for tuning')
    lock=json.loads(selection.read_text())
    prior=json.loads(args.prior_manifest.read_text())
    if sha(args.prior_manifest)!=lock['prior_manifest_sha256']:raise ValueError('Prior manifest differs from lock')
    dataset=FaceCropDataset(args.manifest,'test');manifest=dataset.manifest
    if not manifest.get('evaluation_only'):raise ValueError('Final data must be explicitly evaluation-only')
    validate_manifest(manifest)
    expected={f'youtube:{a}' for pair in lock['reservation_source_pairs'] for a in pair}
    expected|={f'Deepfakes:{a}_{b}' for a,b in lock['reservation_source_pairs']}|{f'Deepfakes:{b}_{a}' for a,b in lock['reservation_source_pairs']}
    if {v['video_id'] for v in manifest['videos']}!=expected:raise ValueError('Final video set differs from locked reservation')
    final_sources={s for v in manifest['videos'] for s in v['source_ids']}
    if final_sources & set(lock['reservation_excluded_sources']):raise ValueError('Final sources overlap previous data')
    if {v['video_sha256'] for v in manifest['videos']} & {v['video_sha256'] for v in prior['videos']}:
        raise ValueError('Identical video content crossed into final data')
    if {s['crop_sha256'] for s in dataset.samples} & {s['crop_sha256'] for s in prior['samples']}:
        raise ValueError('Identical crop crossed into final data')
    torch.set_num_threads(args.threads)
    device=choose_device(args.device)
    loaded={}
    for name,record in lock['models'].items():
        path=folder/record['checkpoint_file']
        if sha(path)!=record['checkpoint_sha256']:raise ValueError('Checkpoint changed after selection')
        model,checkpoint=load_checkpoint(path,device)
        settings=checkpoint['detector']
        if checkpoint['decision_threshold']!=record['threshold']:raise ValueError('Threshold differs from lock')
        if settings['score_threshold']!=manifest['detection_threshold'] or settings['interval_seconds']!=manifest['interval_seconds'] or settings.get('max_detection_size')!=manifest.get('detection_input_max_side'):
            raise ValueError('Final preprocessing differs from locked checkpoint')
        loaded[name]=model
    original=loaded['frozen_baseline'].encoder.state_dict()
    fine=loaded['layer4_finetuned'].encoder.state_dict()
    assert all(torch.equal(value,fine[name]) for name,value in original.items() if not name.startswith('layer4.'))
    if len(dataset):
        features,labels=cache_prefix(loaded['frozen_baseline'],dataset,device,args.batch_size)
    else:features,labels=torch.empty((0,256,14,14)),torch.empty(0)
    print('Final evaluation inputs:',len(manifest['videos']),'videos;',len(dataset),'crops; device:',device,flush=True)
    rows_by_model={};results={}
    for name,model in loaded.items():
        predictions=[]
        with torch.inference_mode():
            for start in range(0,len(dataset),args.batch_size):
                scores=torch.sigmoid(model.forward_from_prefix(features[start:start+args.batch_size].to(device))).cpu()
                if not torch.isfinite(scores).all():raise RuntimeError('Nonfinite final scores')
                predictions.extend(scores.tolist())
        record=lock['models'][name];threshold=record['threshold']
        rows=aggregate_rows(dataset,predictions,threshold,lock['minimum_valid_frames'])
        rows_by_model[name]=rows
        results[name]={'threshold':threshold,'video_metrics':video_metrics(rows,threshold),
                       'crop_metrics':binary_metrics([s['label'] for s in dataset.samples],predictions,threshold),
                       'reference_at_0_5':video_metrics(aggregate_rows(dataset,predictions,.5,lock['minimum_valid_frames']),.5),
                       'videos':rows,'unavailable_videos':[r for r in rows if r['status']!='classified'],
                       'errors':[r for r in rows if r['status']=='classified' and r['prediction']!=r['label']]}
        print(name,json.dumps(results[name]['video_metrics']),flush=True)
    intervals=bootstrap(rows_by_model,lock['models'],lock['bootstrap_resamples'],lock['bootstrap_seed'])
    report={'status':'fresh_final_evaluation_completed_without_retuning','locked_selection_sha256':sha(selection),
            'final_manifest_sha256':sha(args.manifest),'prior_manifest_sha256':sha(args.prior_manifest),
            'preselected_model_by_validation':lock['preferred_model_by_validation'],
            'models':results,'uncertainty':intervals,'source_group_overlap':False,'identical_video_or_crop_overlap':False,
            'preprocessing':{'detection_threshold':manifest['detection_threshold'],'detection_input_max_side':manifest.get('detection_input_max_side'),
                             'interval_seconds':manifest['interval_seconds'],'minimum_valid_frames':lock['minimum_valid_frames']},
            'limitations':['Custom source-group Deepfakes/c23 subset, not official FF++ benchmark splits.',
                           'Scores remain uncalibrated; thresholds were optimized on only 32 validation videos.',
                           'Source-ID separation is verified; identity-disjointness across different IDs is not established.',
                           'Largest-face selection assumes the manipulated subject is primary; no tracking or multi-person aggregation.']}
    (folder/'final_evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,(name,result) in zip(axes[:2],results.items()):
        metrics=result['video_metrics'];cm=np.array(metrics.get('confusion_matrix_true_rows_predicted_columns_0_1',[[0,0],[0,0]]))
        ax.imshow(cm,cmap='Blues')
        for (i,j),value in np.ndenumerate(cm):ax.text(j,i,str(value),ha='center',va='center')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Authentic','Manipulated'],yticklabels=['Authentic','Manipulated'],
               xlabel='Predicted',ylabel='True',title=f'{name}\nthreshold={result["threshold"]:.3f}')
        available=[r for r in result['videos'] if r['status']=='classified']
        if len({r['label'] for r in available})==2:
            fpr,tpr,_=roc_curve([r['label'] for r in available],[r['score'] for r in available])
            axes[2].plot(fpr,tpr,label=f'{name}: AUC {metrics["roc_auc"]:.3f}')
    axes[2].plot([0,1],[0,1],'--',color='gray');axes[2].set(xlabel='False-positive rate',ylabel='True-positive rate',title='Fresh final video ROC')
    axes[2].legend(fontsize=8);fig.tight_layout();fig.savefig(folder/'fresh_final_metrics.png',dpi=160);fig.savefig(folder/'fresh_final_metrics.pdf');plt.close(fig)
    print('Final report:',folder/'final_evaluation.json',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    select_parser=commands.add_parser('select')
    select_parser.add_argument('--baseline-run',type=Path,required=True)
    select_parser.add_argument('--finetuned-run',type=Path,required=True)
    select_parser.add_argument('--reservation',type=Path,required=True)
    select_parser.add_argument('--output',type=Path,required=True)
    eval_parser=commands.add_parser('evaluate')
    eval_parser.add_argument('--selection',type=Path,required=True)
    eval_parser.add_argument('--manifest',type=Path,required=True)
    eval_parser.add_argument('--prior-manifest',type=Path,required=True)
    eval_parser.add_argument('--batch-size',type=int,default=16)
    eval_parser.add_argument('--threads',type=int,default=2)
    eval_parser.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    args=parser.parse_args()
    if args.command=='select':select(args)
    else:
        if args.batch_size<1 or args.threads<1:raise ValueError('Batch size and threads must be positive')
        evaluate(args)


if __name__=='__main__':main()
