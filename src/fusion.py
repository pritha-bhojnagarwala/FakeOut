"""Small JSON-only adaptive score fusion, bound to the deployed branch models."""
import hashlib
import json
from pathlib import Path

import numpy as np

BRANCHES = ('spatial', 'temporal', 'frequency', 'motion')


def valid_score(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) and 0 <= value <= 1


def inputs(scores):
    """Missing values are masked, never treated as genuine predictions."""
    p = np.asarray([[v if valid_score(v) else .5 for v in row] for row in scores], dtype=np.float64)
    mask = np.asarray([[valid_score(v) for v in row] for row in scores], dtype=bool)
    logit = np.log(np.clip(p, .0001, .9999) / (1 - np.clip(p, .0001, .9999)))
    differences = np.stack([np.abs(p[:, i] - p[:, j]) * mask[:, i] * mask[:, j]
                            for i in range(4) for j in range(i + 1, 4)], axis=1)
    features = np.concatenate([p - .5, logit / 8, mask.astype(float), differences], axis=1)
    return features, logit, mask


def member_prediction(member, features, logits, mask):
    h = features
    if member['hidden']:
        h = np.tanh(h @ np.asarray(member['hidden_weight']).T + np.asarray(member['hidden_bias']))
    gate = h @ np.asarray(member['gate_weight']).T + np.asarray(member['gate_bias'])
    gate = np.where(mask, gate, -1e9)
    gate -= gate.max(axis=1, keepdims=True)
    weights = np.exp(gate) * mask
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    scale = np.logaddexp(0, np.asarray(member['raw_scale']))
    value = member['bias'] + np.sum(weights * (logits * scale + np.asarray(member['offset'])), axis=1)
    return value, weights


def predict(model, scores):
    features, logits, mask = inputs(scores)
    members = [member_prediction(m, features, logits, mask) for m in model['members']]
    raw = np.mean([m[0] for m in members], axis=0)
    weights = np.mean([m[1] for m in members], axis=0)
    calibrated = raw * model.get('calibration', {}).get('slope', 1.) + model.get('calibration', {}).get('bias', 0.)
    probabilities = 1 / (1 + np.exp(-np.clip(calibrated, -50, 50)))
    return probabilities, weights, mask.sum(axis=1), raw


class FusionPredictor:
    def __init__(self, path, branch_paths=None):
        self.path = Path(path)
        self.model = json.loads(self.path.read_text())
        if self.model.get('format') != 'adaptive_score_fusion_v1':
            raise ValueError('Unsupported fusion model')
        if branch_paths is not None:
            for name in BRANCHES:
                expected = self.model['branch_bindings'][name]
                path = branch_paths.get(name)
                if path is None or hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected['sha256']:
                    raise ValueError('Fusion model does not match branch: ' + name)
        # Check every additional dependent model, not just its top-level manifest.
        root = Path(__file__).resolve().parents[1]
        for relative, expected in self.model.get('dependencies_sha256', {}).items():
            if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
                raise ValueError('Fusion dependency changed: ' + relative)

    def __call__(self, branches):
        scores = [branches.get(b, {}).get('score') if branches.get(b, {}).get('status') == 'complete' else None for b in BRANCHES]
        count = sum(valid_score(s) for s in scores)
        if count < 2:
            return {'status': 'insufficient_evidence', 'score': None, 'prediction': 'inconclusive', 'available_branches': count}
        score, weights, _, _ = predict(self.model, [scores])
        value = float(score[0])
        return {'status': 'complete', 'score': value,
                'prediction': 'manipulated' if value >= self.model['threshold'] else 'authentic',
                'decision_threshold': self.model['threshold'], 'available_branches': count,
                'weights': {b: float(w) for b, w in zip(BRANCHES, weights[0], strict=True)},
                'model_id': self.model['model_id'], 'score_type': 'learned fusion score; not a real-world probability guarantee'}

    def attach(self, result):
        result['fusion'] = self(result.get('branches', {}))
        shifted = result.get('recheck', {}).get('result')
        if shifted is not None:
            self.attach(shifted)
        return result
