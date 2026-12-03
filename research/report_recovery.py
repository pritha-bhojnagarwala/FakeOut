"""Compact motion routing and temporal recovery results, without model promotion."""
import json
from .recovery_common import RUN


def pct(x):return '—' if x is None else f'{100*x:.2f}%'


def main():
    lines=['Motion fallback and matched-encoder GRU experiment','',
        'Models and thresholds selected/frozen before diagnostic replays. No new datasets, cross-branch fusion, or automatic demo replacement.',
        'Repeated tests are development diagnostics, not new independent confirmation.','',
        'Model | covered | balanced accuracy | fake recall | genuine false-positive rate']
    for split in ('celeb_replay','dfd_replay','ffpp_replay'):
        lines+=['',split]
        p=RUN/'motion_fallback'/(split+'.json')
        if p.exists():
            for name,r in json.loads(p.read_text())['policies'].items():
                m=r['overall'];lines.append(f"motion/{name} | {m['covered']}/{m['expected']} | {pct(m['balanced_accuracy'])} | {pct(m['recall'])} | {pct(m['false_positive_rate'])}")
        p=RUN/'evaluation'/split/'report.json'
        if p.exists():
            r=json.loads(p.read_text())
            for name,v in {**r['baselines'],**r['scores']}.items():
                m=v['metrics']['overall'];lines.append(f"GRU/{name} | {v['covered']}/{v['expected']} | {pct(m.get('balanced_accuracy'))} | {pct(m.get('recall'))} | {pct(m.get('false_positive_rate'))}")
    out=RUN/'summary';out.mkdir(exist_ok=True);(out/'results.txt').write_text('\n'.join(lines)+'\n')
    print('Recovery report:',out/'results.txt',flush=True)


if __name__=='__main__':main()
