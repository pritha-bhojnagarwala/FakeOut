"""Readable validation and diagnostic comparisons for steps 1–4."""
import json
from .full_ffpp import write_json
from .robust_common import ROOT,RUN,PARENT


def pct(v):return '—' if v is None else f'{100*v:.2f}%'


def line(name,metric,covered,expected):
    return f"{name} | {covered}/{expected} | {pct(metric.get('balanced_accuracy'))} | {pct(metric.get('recall'))} | {pct(metric.get('false_positive_rate'))} | {pct(metric.get('roc_auc'))}"


def main():
    lines=['FakeOut robustness experiments: steps 1–4','',
        'No branch fusion. Models, subsets, pooling and thresholds selected from validation only.',
        'All replay datasets were previously examined. No claim of new independent confirmation.',
        'Unavailable cases are not counted as correct. Motion flags do not establish physiological causes.','',
        'Validation experiments','Model | covered | balanced accuracy | fake recall | genuine false-positive rate | AUC']
    details={}
    for name in ('matched_pairs','matched_pairs_blends'):
        p=RUN/'spatial'/name/'report.json'
        if p.exists():
            r=json.loads(p.read_text());details['spatial_'+name]=r
            lines.append(line('spatial_'+name,r['metrics']['overall'],r['covered'],r['expected']))
    for branch in ('frequency','motion'):
        p=RUN/branch/'report.json'
        if p.exists():
            r=json.loads(p.read_text());details[branch]=r
            lines.append(line(branch,r['metrics']['overall'],r['covered'],r['expected']))
    if 'motion' in details:
        r=details['motion'];reference=r['trials']['all:available']
        lines.extend(['','Motion validation subsets; default chosen: '+r['selected_subset'],
            'Subset | covered | balanced accuracy | fake recall | genuine false-positive rate | AUC'])
        for key,value in r['trials'].items():lines.append(line(key,value['metrics']['overall'],value['covered'],value['expected']))
        lines.extend(['','Each subset was fitted on training OOF predictions, not on validation or test labels.',
            'Subset comparisons can change both classifier weights and coverage; they are not causal explanations.'])
    for split,parent in [('celeb_replay','final'),('dfd_replay','external'),('ffpp_replay',None)]:
        p=RUN/'evaluation'/split/'report.json'
        if not p.exists():continue
        r=json.loads(p.read_text());lines.extend(['',split+' (previously examined dataset)',
            'Model | covered | balanced accuracy | fake recall | genuine false-positive rate | AUC'])
        if parent:
            old=json.loads((PARENT/parent/'report.json').read_text())
            for family in ('baseline_original','candidate'):
                for branch in ('spatial','frequency','motion'):
                    value=old['scores'][family][branch]
                    lines.append(line(('original' if family=='baseline_original' else 'transfer_v1')+'_'+branch,
                        value['metrics']['overall'],value['covered'],value['expected']))
        else:
            old=json.loads((ROOT/'runs/spatial_full_local_fresh_v1/report.json').read_text())
            lines.append(line('original_spatial',old['test']['overall'],old['test']['overall']['count'],2000))
            old=json.loads((ROOT/'runs/final_remaining_branches_v1/report.json').read_text())
            for branch in ('frequency','motion'):
                value=old['branches'][branch];metric=value['metrics']['overall']
                lines.append(line('original_'+branch,metric,metric['count'],2000))
        for key,value in r['scores'].items():lines.append(line(key,value['metrics']['overall'],value['covered'],value['expected']))
        lines.extend(['','Individual motion classifiers'])
        for key,value in r['motion_classifiers'].items():
            if 'metrics' in value:lines.append(line(key,value['metrics']['overall'],value['covered'],value['expected']))
    out=RUN/'summary';out.mkdir(exist_ok=True)
    (out/'results.txt').write_text('\n'.join(lines)+'\n')
    write_json(out/'validation_comparisons.json',details)
    print('Robustness report updated:',out/'results.txt',flush=True)


if __name__=='__main__':main()
