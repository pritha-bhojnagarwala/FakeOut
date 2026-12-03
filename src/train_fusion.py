"""Grouped stacking of frozen branch scores; test sets remain outside fitting."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn

from .full_ffpp import digest, write_json
from .fusion import BRANCHES, inputs, predict
from .robust_common import lock_config
from .transfer_common import weights, metrics, selection_loss

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/fusion_v1'
TRANSFER = ROOT / 'runs/transfer_v1'
SEED = 20261130
CONFIGS = [{'hidden': h, 'decay': d, 'epochs': 300, 'drop_probability': .15}
           for h, d in [(0, .02), (8, .02), (8, .08), (16, .04)]]
SEEDS = (SEED, SEED + 1, SEED + 2)
PATHS = {'spatial': ROOT/'runs/spatial_full_local_fresh_v1/selected.pt',
         'temporal': ROOT/'runs/temporal_gru_v1/best.pt',
         'frequency': ROOT/'runs/frequency_fft_v1/report.json',
         'motion': ROOT/'runs/motion_upgrade_hybrid_v1/model.json'}


def development():
    manifest = json.loads((TRANSFER/'manifest.json').read_text())
    videos = [v for v in manifest['videos'] if v['split'] == 'val']
    maps = {b: {v['video_id']: v for v in json.loads((TRANSFER/b/'report.json').read_text())['baseline_scores']}
            for b in BRANCHES if b != 'motion'}
    motion = json.loads((ROOT/'runs/recovery_v3/motion_fallback/primary_validation_scores.json').read_text())
    rows = []
    for v in videos:
        scores = []
        for b in BRANCHES:
            if b == 'motion':
                scores.append(motion.get(v['video_id']))
            else:
                r = maps[b].get(v['video_id'])
                if r is not None:
                    assert r['video_sha256'] == v['video_sha256'] and r['label'] == v['label']
                scores.append(r['score'] if r else None)
        rows.append({**v, 'branch_scores': scores})
    return rows


def split_groups(rows):
    """One in four source groups per domain reserved for calibration only."""
    rng = np.random.default_rng(SEED)
    assignment = {}
    for domain in sorted({v['domain'] for v in rows}):
        groups = sorted({v['group_id'] for v in rows if v['domain'] == domain})
        rng.shuffle(groups)
        n = max(1, round(len(groups) * .25))
        for group in groups[:n]:assignment[(domain, group)] = 'calibration'
        for i, group in enumerate(groups[n:]):assignment[(domain, group)] = i % 4
    return assignment


class Gate(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.hidden = hidden
        self.layer = nn.Linear(18, hidden) if hidden else None
        self.gate = nn.Linear(hidden or 18, 4)
        if not hidden:
            # Constant weights comparator, fitted jointly with branch calibration.
            self.gate.weight.requires_grad_(False)
            nn.init.zeros_(self.gate.weight)
        else:
            nn.init.normal_(self.gate.weight, std=.02)
        nn.init.zeros_(self.gate.bias)
        self.raw_scale = nn.Parameter(torch.full((4,), .54132485))
        self.offset = nn.Parameter(torch.zeros(4))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, features, logits, mask):
        hidden = torch.tanh(self.layer(features)) if self.hidden else features
        gate = self.gate(hidden).masked_fill(~mask, -1e9)
        weight = gate.softmax(dim=1) * mask
        return self.bias + (weight * (logits * nn.functional.softplus(self.raw_scale) + self.offset)).sum(dim=1)

    def export(self):
        packet = {'hidden': self.hidden, 'gate_weight': self.gate.weight.detach().tolist(),
                  'gate_bias': self.gate.bias.detach().tolist(), 'raw_scale': self.raw_scale.detach().tolist(),
                  'offset': self.offset.detach().tolist(), 'bias': float(self.bias.detach())}
        if self.hidden:
            packet.update(hidden_weight=self.layer.weight.detach().tolist(), hidden_bias=self.layer.bias.detach().tolist())
        return packet


def fit(rows, config, seed):
    torch.manual_seed(seed)
    model = Gate(config['hidden'])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.015, weight_decay=config['decay'])
    scores = [v['branch_scores'] for v in rows]
    y = torch.tensor([v['label'] for v in rows], dtype=torch.float32)
    mass = torch.from_numpy(weights(rows))
    for epoch in range(config['epochs']):
        # Independent branch dropout teaches graceful degradation, never label-conditioned.
        augmented = [list(s) for s in scores]
        if epoch % 2:
            drops = torch.rand((len(rows), 4)).numpy() < config['drop_probability']
            for i, row in enumerate(augmented):
                if sum(s is not None for s in row) >= 3:
                    candidates = [j for j, s in enumerate(row) if s is not None and drops[i, j]]
                    for j in candidates[:sum(s is not None for s in row) - 2]:row[j] = None
        f, z, mask = inputs(augmented)
        f, z, mask = torch.tensor(f, dtype=torch.float32), torch.tensor(z, dtype=torch.float32), torch.tensor(mask)
        optimizer.zero_grad(set_to_none=True)
        loss = (nn.functional.binary_cross_entropy_with_logits(model(f, z, mask), y, reduction='none') * mass).mean()
        # Shrink expert recalibration toward identity and biases toward zero.
        loss += .01 * ((nn.functional.softplus(model.raw_scale) - 1).square().mean() + model.offset.square().mean() + model.bias.square())
        assert torch.isfinite(loss)
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 3.); optimizer.step()
    packet = model.export()
    f, z, mask = inputs(scores)
    with torch.inference_mode():reference = model(torch.tensor(f, dtype=torch.float32), torch.tensor(z, dtype=torch.float32), torch.tensor(mask)).sigmoid().numpy()
    candidate = {'members': [packet]}
    np.testing.assert_allclose(predict(candidate, scores)[0], reference, atol=2e-6, rtol=2e-6)
    return packet


def predict_rows(model, rows, missing=None):
    source = [list(r['branch_scores']) for r in rows]
    if missing is not None:
        for scores in source:scores[missing] = None
    p, _, counts, _ = predict(model, source)
    return [{**r, 'score': float(s)} for r, s, c in zip(rows, p, counts, strict=True) if c >= 2]


def calibrate(raw, rows):
    y = np.asarray([r['label'] for r in rows]); mass = weights(rows)
    def objective(parameters):
        slope, bias = parameters; z = raw * slope + bias
        return np.average(np.logaddexp(0, z) - y*z, weights=mass) + .02*((slope-1)**2 + bias**2)
    result = minimize(objective, [1., 0.], bounds=[(.25, 4.), (-2., 2.)], method='L-BFGS-B')
    assert result.success
    return {'slope': float(result.x[0]), 'bias': float(result.x[1]), 'fit_split': 'reserved source-group calibration only'}


def threshold(rows):
    # Maximize class/domain-balanced correctness under a predeclared false-alarm budget.
    cuts = sorted({0., 1., *[float(np.nextafter(r['score'], np.inf)) for r in rows]})
    mass = weights(rows); y = np.asarray([r['label'] for r in rows]); p = np.asarray([r['score'] for r in rows])
    domains = {d: np.asarray([r['domain'] == d and r['label'] == 0 for r in rows]) for d in {r['domain'] for r in rows}}
    choices = []
    for cut in cuts:
        flags = p >= cut
        fprs = [float(flags[m].mean()) for m in domains.values() if m.any()]
        if max(fprs) <= .15 + 1e-10:
            choices.append((float(np.average(flags == y, weights=mass)), -abs(cut-.5), cut))
    assert choices
    return max(choices)[2]


def main():
    torch.set_num_threads(1); RUN.mkdir(exist_ok=True)
    if (RUN/'selection_lock.json').exists():
        print('Preserving completed fusion selection.', flush=True); return
    source = development()
    assignment = split_groups(source)
    rows = [r for r in source if sum(s is not None for s in r['branch_scores']) >= 2]
    for r in rows:r['fusion_partition'] = assignment[(r['domain'], r['group_id'])]
    train = [r for r in rows if r['fusion_partition'] != 'calibration']
    calibration = [r for r in rows if r['fusion_partition'] == 'calibration']
    paths = [TRANSFER/'manifest.json', *[TRANSFER/b/'report.json' for b in BRANCHES],
             ROOT/'runs/recovery_v3/motion_fallback/primary_validation_scores.json',
             ROOT/'runs/recovery_v3/motion_fallback/selection_lock.json']
    source_paths = [Path(__file__), Path(__file__).with_name('fusion.py'), Path(__file__).with_name('transfer_common.py')]
    protocol = {'format': 'fusion_v1', 'seed': SEED, 'configs': CONFIGS, 'ensemble_seeds': SEEDS,
                'inputs': 'Original deployed spatial, GRU, FFT/DCT and hybrid motion scores only; no identity, label or dataset input.',
                'branch_bindings': {b: {'path': str(p.relative_to(ROOT)), 'sha256': digest(p)} for b, p in PATHS.items()},
                'data_sources_sha256': {str(p.relative_to(ROOT)): digest(p) for p in paths},
                'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
                'training': 'Base-model validation scores split by source group: 75% four-fold model selection, 25% reserved calibration. No base-model training scores used.',
                'base_validation_caveat': 'Base models previously used these validation videos for epoch/threshold choice; this is grouped stacking development, not an independent validation claim.',
                'selection': 'Average class/domain-balanced BCE and worst represented two-class-domain BCE on grouped out-of-fold predictions; regularized constant/adaptive gates.',
                'threshold': 'Maximize class/domain-balanced accuracy on reserved calibration; <=15% genuine FPR in each represented calibration domain.',
                'test_rule': 'Freeze model before replay of previously examined FF++, Celeb-DF and DFD; no test-driven refitting.',
                'counts': {'development': len(train), 'calibration': len(calibration), 'unavailable': len(source)-len(rows)}}
    # JSON round-trip normalizes tuple seeds for resumable comparison.
    lock_config(RUN/'protocol.json', json.loads(json.dumps(protocol)))
    write_json(RUN/'development_manifest.json', {'videos': rows})
    trials = []
    for number, config in enumerate(CONFIGS):
        path = RUN/f'cv_{number}.json'
        if path.exists():trial = json.loads(path.read_text()); assert trial['config'] == config
        else:
            oof = []
            for fold in range(4):
                fitting = [r for r in train if r['fusion_partition'] != fold]
                held = [r for r in train if r['fusion_partition'] == fold]
                assert not {(r['domain'],r['group_id']) for r in fitting} & {(r['domain'],r['group_id']) for r in held}
                members = [fit(fitting, config, seed) for seed in SEEDS]
                oof.extend(predict_rows({'members': members}, held))
                print('Fusion grouped CV', number+1, '/',len(CONFIGS),'fold',fold+1, flush=True)
            trial = {'config': config, 'selection_loss': selection_loss(oof), 'out_of_fold_scores': oof}
            write_json(path, trial)
        trials.append(trial)
        print('Fusion candidate',config,'OOF loss',trial['selection_loss'],flush=True)
    selected = min(range(len(trials)), key=lambda i: trials[i]['selection_loss'])
    config = CONFIGS[selected]
    model = {'format': 'adaptive_score_fusion_v1', 'model_id': 'fusion_v1', 'branches': BRANCHES,
             'members': [fit(train, config, seed) for seed in SEEDS], 'branch_bindings': protocol['branch_bindings']}
    # Bind nested estimators as well as top-level branch manifests.
    dependencies = ['runs/temporal_gru_v1/test_selection_lock.json','runs/temporal_gru_v1/test_selection_lock.sha256',
                    'runs/motion_upgrade_hybrid_v1/aggregate.joblib','runs/motion_upgrade_dense_heads_v1/model.json',
                    'runs/motion_upgrade_dense_heads_v1/classifiers.joblib','runs/motion_mouth_speech_head_v1/model.json',
                    'runs/motion_mouth_speech_head_v1/classifier.joblib']
    model['dependencies_sha256'] = {p:digest(ROOT/p) for p in dependencies}
    raw = predict(model, [r['branch_scores'] for r in calibration])[3]
    model['calibration'] = calibrate(raw, calibration)
    calibrated = predict_rows(model, calibration)
    model['threshold'] = threshold(calibrated)
    write_json(RUN/'model.json', model)
    report = {'selected_config': config, 'selected_trial': selected, 'counts': protocol['counts'],
              'cv_losses': [t['selection_loss'] for t in trials], 'calibration_metrics': metrics(calibrated, model['threshold']),
              'calibration_scores': calibrated, 'threshold': model['threshold'], 'test_evaluated': False,
              'missing_branch_stress': {b: metrics(predict_rows(model, calibration, i), model['threshold'])
                                        for i,b in enumerate(BRANCHES)},
              'mean_calibration_weights': dict(zip(BRANCHES, predict(model, [r['branch_scores'] for r in calibration])[1].mean(axis=0).tolist(), strict=True))}
    write_json(RUN/'report.json', report)
    write_json(RUN/'selection_lock.json', {'model_sha256': digest(RUN/'model.json'), 'protocol_sha256': digest(RUN/'protocol.json'),
                                          'report_sha256': digest(RUN/'report.json'), 'source_sha256': protocol['source_sha256'],
                                          'threshold': model['threshold'], 'test_accessed_for_fitting': False})
    print('COMPLETE fusion selection', config, 'threshold', model['threshold'], report['calibration_metrics'], flush=True)


if __name__ == '__main__':main()
