#!/usr/bin/env python3
"""Reuse Equal-20.1K images to decompose update-count and allocation effects."""
from __future__ import annotations
import hashlib, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import update_matched_56k_20261028 as matched

RUN_ROOT = HERE.parents[1]
N = 10_000
BATCH = 16
REPS = 200
BOOT_SEED = 20261029
SEED = 20261401


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_samples(path: Path) -> list[Path]:
    files = [path / f'sample_{i:05d}.png' for i in range(N)]
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    for bi in range(math.ceil(N / BATCH)):
        marker = path / f'batch_{bi:05d}.complete'
        expected_n = min(BATCH, N - bi * BATCH)
        expected = f'samples={expected_n} seed={SEED + bi}\n'
        if not marker.is_file() or marker.read_text() != expected:
            raise RuntimeError(f'RNG batch marker mismatch: {marker}')
    return files


def main() -> None:
    import torch
    start = time.time()
    module = matched.load_evaluator()
    device = torch.device('cuda:0')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected only the already authorized GPU')
    if torch.cuda.get_device_name(0) != 'Tesla V100-SXM2-32GB':
        raise RuntimeError('Unexpected visible GPU')

    equal20_dir = RUN_ROOT / 'arms/equal/evaluation' / f'samples_50k_seed{SEED}'
    equal14_dir = HERE / 'equal_14k' / f'samples_10k_seed{SEED}'
    ma_dir = HERE / 'merge_aware_56k' / f'samples_10k_seed{SEED}'
    sample_dirs = {'equal_20.1k': equal20_dir, 'equal_14k': equal14_dir, 'merge_aware_56k': ma_dir}
    files = {k: check_samples(v) for k, v in sample_dirs.items()}

    plan = json.loads((HERE / 'plan.json').read_text())
    reference_path = Path(plan['reference_stats'])
    out_feature = HERE / 'features_equal_20.1k.npy'
    module.wait_for_memory(4000)
    block = module.InceptionV3.BLOCK_INDEX_BY_DIM[module.FID_DIMS]
    inception = module.InceptionV3([block]).to(device).eval()
    acts = module.fid_score.get_activations(files['equal_20.1k'], inception,
        batch_size=module.FID_BATCH, dims=module.FID_DIMS, device=device, num_workers=2)
    x20 = np.asarray(acts, dtype=np.float32)
    np.save(out_feature, x20, allow_pickle=False)
    del inception
    torch.cuda.empty_cache()

    feats = {
        'equal_20.1k': x20,
        'equal_14k': np.load(HERE / 'features_equal_14k.npy', allow_pickle=False),
        'merge_aware_56k': np.load(HERE / 'features_merge_aware_56k.npy', allow_pickle=False),
    }
    for name, x in feats.items():
        if x.shape != (N, module.FID_DIMS) or not np.isfinite(x).all():
            raise RuntimeError(f'Invalid features for {name}: {x.shape}')

    with np.load(reference_path) as ref:
        real_mean = torch.as_tensor(ref['mu'], dtype=torch.float64, device=device)
        real_cov = torch.as_tensor(ref['sigma'], dtype=torch.float64, device=device)
    eig, vec = torch.linalg.eigh(real_cov)
    real_sqrt = (vec * eig.clamp_min(0).sqrt().unsqueeze(0)) @ vec.T

    rng = np.random.default_rng(BOOT_SEED)
    draws_idx = [rng.integers(0, N, size=N, dtype=np.int32) for _ in range(REPS)]
    draws = np.empty((REPS, 3), dtype=np.float64)
    points = {}
    order = ['equal_20.1k', 'equal_14k', 'merge_aware_56k']
    for arm_i, arm in enumerate(order):
        x = torch.as_tensor(feats[arm], dtype=torch.float64, device=device)
        gm = x.mean(0)
        centered = x - gm
        full_cov = centered.T @ centered / (N - 1)
        points[arm] = float(matched.fid_torch(gm, full_cov, real_mean, real_cov, real_sqrt, torch).item())
        for bi, idx in enumerate(draws_idx):
            w_np = np.bincount(idx, minlength=N).astype(np.float64)
            w = torch.as_tensor(w_np, dtype=torch.float64, device=device)
            s = centered.T @ w
            mean = gm + s / N
            scatter = centered.T @ (centered * w[:, None]) - torch.outer(s, s) / N
            cov = scatter / (N - 1)
            draws[bi, arm_i] = float(matched.fid_torch(mean, cov, real_mean, real_cov, real_sqrt, torch).item())
        del x, centered, full_cov
        torch.cuda.empty_cache()

    def diff_summary(left: str, right: str, col_left: int, col_right: int) -> dict:
        d = draws[:, col_left] - draws[:, col_right]
        point = points[left] - points[right]
        return {
            'contrast': f'{left} minus {right}; negative favors the first arm',
            'point_fid_difference': point,
            'bootstrap_mean': float(d.mean()),
            'bootstrap_se': float(d.std(ddof=1)),
            'percentile_95_ci': [float(v) for v in np.percentile(d, [2.5, 97.5])],
            'probability_difference_below_zero': float(np.mean(d < 0)),
        }

    result = {
        'status': 'completed',
        'purpose': 'Three-arm 10K FID decomposition using matched initial noise; Equal-20.1K sample PNGs are reused, with no new generation or training.',
        'training_seed': 20261031,
        'sample_seed': SEED,
        'samples_per_arm': N,
        'fid_dims': module.FID_DIMS,
        'reference_stats': str(reference_path.resolve()),
        'updates_per_branch': {'equal_20.1k': [20100] * 4, 'equal_14k': [14000] * 4, 'merge_aware_56k': [14500, 17500, 12000, 12000]},
        'total_updates': {'equal_20.1k': 80400, 'equal_14k': 56000, 'merge_aware_56k': 56000},
        'fid_10k': points,
        'decomposition': {
            'allocation_at_56k': diff_summary('merge_aware_56k', 'equal_14k', 2, 1),
            'update_count_equal_allocation': diff_summary('equal_14k', 'equal_20.1k', 1, 0),
            'observed_ma_vs_equal_20.1k': diff_summary('merge_aware_56k', 'equal_20.1k', 2, 0),
            'point_identity_check': (points['merge_aware_56k'] - points['equal_20.1k']) - ((points['merge_aware_56k'] - points['equal_14k']) + (points['equal_14k'] - points['equal_20.1k'])),
        },
        'bootstrap': {'method': 'paired image-index bootstrap, same resampled indices for the three fixed models', 'replicates': REPS, 'seed': BOOT_SEED, 'scope': 'sampling uncertainty conditional on these checkpoints and reference; not training-seed uncertainty'},
        'sample_paths': {k: str(v.resolve()) for k, v in sample_dirs.items()},
        'equal_20.1k_feature_cache': {'path': str(out_feature.resolve()), 'sha256': sha256(out_feature), 'shape': list(x20.shape)},
        'elapsed_wall_seconds': time.time() - start,
        'limitations': ['Exploratory 10K FID; not numerically compared with the pre-existing 50K FID.', 'Equal-20.1K images are reused and paired by identical RNG batch markers.', 'Equal update count does not equal equal GPU cost because Merge-aware signal cost is excluded from this checkpoint contrast.'],
    }
    out = HERE / 'decomposition_equal20k_20261028.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)

if __name__ == '__main__':
    main()
