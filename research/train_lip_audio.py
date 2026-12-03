"""Train synchronization mismatch detection from aligned speech and controlled offsets."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .full_ffpp import digest, write_json
from .lip_audio import OFFSETS, alignment_features, extract_signals
from .motion import LANDMARKER
from .train_spatial import binary_metrics


def extract_job(job):
    video, output, provenance = job
    source = Path('data/lavdf/raw')/video['file']
    path = Path(output)/(video['file'].replace('/', '_')+'.json')
    if path.exists():
        record = json.loads(path.read_text())
        if record['provenance'] != provenance or record['video'] != video:
            raise ValueError('Existing speech record provenance changed')
        return str(path)
    signals = extract_signals(source)
    windows = []
    for window in signals['windows']:
        variants = {str(offset): alignment_features(window['mouth'], window['audio'][str(offset)])
                    for offset in (0., *OFFSETS)}
        if any(value is None for value in variants.values()):
            continue
        windows.append({'start_seconds': window['start_seconds'], 'end_seconds': window['end_seconds'],
                        'features': {key: value.tolist() for key,value in variants.items()}})
    write_json(path, {'provenance': provenance, 'video': video, 'source_sha256': digest(source),
                      'windows': windows, 'reason': signals['reason']})
    return str(path)


def arrays(records, split):
    rows, features, labels = [], [], []
    for record in records:
        if record['video']['split'] != split:
            continue
        for window in record['windows']:
            for offset, values in window['features'].items():
                rows.append({'file': record['video']['file'], 'offset_seconds': float(offset),
                             'start_seconds': window['start_seconds'], 'end_seconds': window['end_seconds']})
                features.append(values)
                labels.append(int(float(offset) != 0))
    counts = Counter((r['file'], target) for r,target in zip(rows, labels, strict=True))
    files = {r['file'] for r in rows}
    weights = np.array([len(rows)/(2*len(files)*counts[(r['file'], target)])
                        for r,target in zip(rows, labels, strict=True)])
    return rows, np.array(features), np.array(labels), weights


def pooled(rows, scores):
    grouped = defaultdict(list)
    for row, value in zip(rows,scores,strict=True):
        grouped[(row['file'],row['offset_seconds'])].append(float(value))
    return [{'file': key[0], 'offset_seconds': key[1], 'target': int(key[1] != 0),
             'score': float(np.mean(values))} for key,values in grouped.items()]


def threshold(rows, budget_rate=.1):
    negatives = sorted((r['score'] for r in rows if r['target']==0), reverse=True)
    return math.nextafter(negatives[math.floor(budget_rate*len(negatives))], math.inf)


def metrics(rows, cutoff):
    result = binary_metrics([r['target'] for r in rows], [r['score'] for r in rows], cutoff)
    (tn,fp),(fn,tp) = result['confusion_matrix_true_rows_predicted_columns_0_1']
    result['false_positive_rate'] = fp/(tn+fp)
    result['miss_rate'] = fn/(tp+fn)
    result['balanced_accuracy'] = ((tn/(tn+fp))+(tp/(tp+fn)))/2
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    protocol_path = Path('data/lavdf/speech_protocol.json')
    protocol = json.loads(protocol_path.read_text())
    if digest('data/lavdf/metadata.min.json') != protocol['metadata_sha256']:
        raise ValueError('Metadata changed')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output/'report.json').exists():
        raise FileExistsError('Completed training report already exists')
    records_path = output/'records'
    records_path.mkdir(exist_ok=True)
    provenance = {'extractor_sha256': digest(Path(__file__).with_name('lip_audio.py')),
                  'landmarker_sha256': digest(LANDMARKER), 'protocol_sha256': digest(protocol_path),
                  'trainer_sha256': digest(__file__)}
    config_path = output/'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != provenance:
        raise ValueError('Existing run provenance changed')
    write_json(config_path, provenance)
    videos = protocol['videos']
    paths, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_job,(v,str(records_path),provenance)):v for v in videos}
        for future in as_completed(futures):
            try:
                paths.append(future.result())
            except Exception as error:
                failures.append({'file':futures[future]['file'],'error':str(error)})
            if (len(paths)+len(failures)) % 100 == 0:
                write_json(output/'status.json', {'state':'extracting','completed':len(paths),
                    'expected':len(videos),'failures':failures})
                print('Speech extraction',len(paths),'/',len(videos),'failures',len(failures),flush=True)
    if failures:
        raise RuntimeError('Speech extraction failed; inspect status.json')
    records = [json.loads(Path(path).read_text()) for path in sorted(paths)]
    train_rows,train_x,train_y,weights = arrays(records,'train')
    val_rows,val_x,val_y,_ = arrays(records,'dev')
    print('Fitting synchronization classifier',len(train_rows),'training windows/offsets',flush=True)
    scaler = StandardScaler().fit(train_x,sample_weight=weights)
    classifier = LogisticRegression(C=.1,max_iter=1000).fit(scaler.transform(train_x),train_y,sample_weight=weights)
    if classifier.n_iter_[0]>=1000:
        raise ValueError('Synchronization classifier failed to converge')
    window_scores = classifier.predict_proba(scaler.transform(val_x))[:,1]
    rows = pooled(val_rows,window_scores)
    cutoff = threshold(rows)
    window_rows = [{**r,'target':int(r['offset_seconds']!=0),'score':float(s)}
                   for r,s in zip(val_rows,window_scores,strict=True)]
    model = {**provenance,'classifier':{'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),
        'coefficients':classifier.coef_[0].tolist(),'intercept':float(classifier.intercept_[0])},
        'threshold':cutoff,'window_threshold':threshold(window_rows),
        'target':'Audio/visual timing mismatch learned from controlled offsets', 'offsets_seconds':list(OFFSETS)}
    report = {'split':'dev','training_clips':len({r['file'] for r in train_rows}),
        'validation_clips':len({r['file'] for r in val_rows}), 'input_clips':dict(Counter(v['split'] for v in videos)),
        'metrics':metrics(rows,cutoff),'scores':rows,
        'limitations':['Shifted audio examples measure timing sensitivity, not accuracy on general deepfakes.',
                       'Synthetic speech and manipulated lips can remain synchronized.',
                       'The features correlate mouth opening with audio energy and do not recognize phonemes.']}
    write_json(output/'model.json',model)
    write_json(output/'report.json',report)
    write_json(output/'status.json',{'state':'complete','test_evaluated':False})
    print('Synchronization validation',report['metrics'],flush=True)


if __name__ == '__main__':
    main()
