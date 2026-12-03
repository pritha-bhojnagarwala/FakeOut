"""Readable campaign results including rejected candidates and deployment state."""
import json
from .full_ffpp import write_json
from .improvement_policy import RUN


def main():
    lines=['Branch and fusion improvement campaign','No test videos used for fitting or model choice. Existing test replays are not independent confirmation.','']
    p=RUN/'selection/branch_trials.json'
    if p.exists():
        branches=json.loads(p.read_text())
        for name,r in branches.items():
            lines.append(name+': '+r['selected'])
            for candidate,trial in r['trials'].items():lines.append(f"  {candidate}: selection loss {trial['selection_loss']:.5f}, coverage {trial['covered']}/{trial['expected']}")
    p=RUN/'fusion/report.json'
    if p.exists():
        r=json.loads(p.read_text());lines+=['','Fusion: '+r['selected_config']['name'],'Deployment eligible: '+str(r['eligible_for_deployment']),str(r['deployment_checks'])]
    for split in ('ffpp_replay','celeb_replay','dfd_replay'):
        p=RUN/'evaluation'/split/'report.json'
        if not p.exists():continue
        lines+=['',split,'Model | coverage | accuracy | balanced accuracy | fake recall | genuine FPR']
        for name,r in json.loads(p.read_text())['results'].items():
            m=r['metrics']['overall'];values=['—' if m.get(k) is None else f'{m[k]*100:.2f}%' for k in ('accuracy','balanced_accuracy','recall','false_positive_rate')]
            lines.append(f"{name} | {r['covered']}/{r['expected']} | "+' | '.join(values))
    (RUN/'results.txt').write_text('\n'.join(lines)+'\n')
    print('Improvement report saved:',RUN/'results.txt',flush=True)


if __name__=='__main__':main()
