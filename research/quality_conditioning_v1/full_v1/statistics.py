"""Four-arm paired-image effects with the fixed external Holm2 family."""
import numpy as np
from research.final_eval_v1.common import require
from research.final_eval_v1.statistics import bootstrap_cells, combine_cells, ci, sign_flip
from .contract import ARMS

CONTRASTS = {'QP-A2': np.array([-1, 0, 0, 1.]),
             'QP-QC': np.array([0, 0, -1, 1.]),
             'QP-QH': np.array([0, -1, 0, 1.])}
METRICS = ('dice', 'cldice', 'full_frame_dice', 'full_frame_cldice')


def holm2(p_values):
    p = np.asarray(p_values, dtype=float)
    require(p.shape == (2,) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
            'Holm2 requires both finite primary p values')
    order = np.argsort(p, kind='stable')
    adjusted = np.empty(2)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * [2, 1]))
    return adjusted


def quality_diagnostics(logits, targets):
    from sklearn.metrics import roc_auc_score, average_precision_score
    logits, targets = np.asarray(logits), np.asarray(targets)
    require(logits.shape == targets.shape and logits.ndim == 2 and len(logits) > 0 and logits.shape[1] == 3
            and np.isfinite(logits).all() and np.isin(targets, [0, 1]).all(),
            'Invalid quality validation arrays')
    result = {}
    for index, attribute in enumerate(('IC', 'Blur', 'LC')):
        target, score = targets[:, index], logits[:, index]
        positive, negative = int(target.sum()), int(len(target) - target.sum())
        prefix = 'quality_' + attribute
        result[prefix + '_positive_support'] = positive
        result[prefix + '_negative_support'] = negative
        result[prefix + '_AUROC'] = ''
        result[prefix + '_AUPRC'] = ''
        if positive and negative:
            result[prefix + '_AUROC'] = float(roc_auc_score(target, score))
            result[prefix + '_AUPRC'] = float(average_precision_score(target, score))
    return result


def analyze_values(metadata, values, dataset, *, n_boot=10000, n_perm=100000):
    values = np.asarray(values, dtype=np.float64)
    require(dataset in ('HRF', 'FIVES198', 'FIVES200'), 'Unknown evaluation cohort')
    expected = {'HRF': 45, 'FIVES198': 198, 'FIVES200': 200}[dataset]
    require(len(metadata) == expected and len({r['file'] for r in metadata}) == expected
            and [r['file'] for r in metadata] == sorted(r['file'] for r in metadata),
            'Cohort membership/count/order differs')
    require(values.shape == (expected, 3, 4, 4) and np.isfinite(values).all()
            and ((values >= 0) & (values <= 1)).all(), 'Incomplete image x3seeds x4arms x4metrics')
    disease = np.array([r['disease'] for r in metadata])
    external = dataset == 'HRF'
    if external:
        require({d: int((disease == d).sum()) for d in set(disease)} ==
                {'h': 15, 'dr': 15, 'g': 15}, 'HRF disease counts differ')
        labels = disease
    else:
        require(set(disease) == {'A', 'D', 'G', 'N'}, 'FIVES diseases differ')
        bad = np.array([int(r['any_bad']) for r in metadata])
        require(np.isin(bad, [0, 1]).all(), 'Invalid FIVES quality membership')
        if dataset == 'FIVES198':
            require(int(bad.sum()) == 67, 'Primary low-quality cohort differs')
        labels = np.array([f'{d}|{q}' for d, q in zip(disease, bad)])
    means = values.mean(axis=1)
    groups = {'all': np.ones(expected, dtype=bool)}
    groups.update({d: disease == d for d in sorted(set(disease))})
    if not external:
        groups.update(good=bad == 0, bad_any=bad == 1)
        groups.update({key + '_0': np.array([int(r[key]) == 0 for r in metadata])
                       for key in ('IC', 'Blur', 'LC')})
        groups.update({f'{d}|{q}': (disease == d) & (bad == q)
                       for d in ('A', 'D', 'G', 'N') for q in (0, 1)})
    descriptive, effects = [], []
    for group, mask in groups.items():
        count = int(mask.sum())
        if count:
            obs, draws, sizes = bootstrap_cells(means[mask].reshape(count, -1),
                                               labels[mask], n=n_boot, seed=0)
            point, samples = combine_cells(obs, draws, sizes)
            point, samples = point.reshape(4, 4), samples.reshape(n_boot, 4, 4)
            sparse = min(sizes.values()) < 10
        else:
            point = samples = None
            sparse = True
        for metric_index, metric in enumerate(METRICS):
            if not external and metric_index >= 2:
                continue
            for arm_index, arm in enumerate(ARMS):
                bounds = ci(samples[:, arm_index, metric_index]) if count > 1 else [None, None]
                seed_means = values[mask, :, arm_index, metric_index].mean(0) if count else None
                descriptive.append(dict(group=group, metric=metric, arm=arm, n_images=count,
                    mean=float(point[arm_index, metric_index]) if count else None,
                    ci_low=float(bounds[0]) if count > 1 else None,
                    ci_high=float(bounds[1]) if count > 1 else None,
                    seed_means=seed_means.tolist() if count else None,
                    seed_SD=float(seed_means.std(ddof=1)) if count else None, sparse=sparse))
            for name, vector in CONTRASTS.items():
                bounds = ci(samples[:, :, metric_index] @ vector) if count > 1 else [None, None]
                effects.append(dict(group=group, metric=metric, contrast=name, n_images=count,
                    estimate=float(point[:, metric_index] @ vector) if count else None,
                    ci_low=float(bounds[0]) if count > 1 else None,
                    ci_high=float(bounds[1]) if count > 1 else None,
                    seed_effects=((values[mask, :, :, metric_index] @ vector).mean(0).tolist()
                                  if count else None), sparse=sparse))
    primary = []
    if external:
        names = ('QP-A2', 'QP-QC')
        delta = np.column_stack([means[:, :, 0] @ CONTRASTS[name] for name in names])
        raw = sign_flip(delta, n=n_perm, seed=0)
        adjusted = holm2(raw)
        primary = [dict(contrast=name, metric='dice', group='all', n_images=45,
                        raw_p=float(raw[index]), holm_p=float(adjusted[index]),
                        reject_alpha005=bool(adjusted[index] <= .05))
                   for index, name in enumerate(names)]
    gaps, standardized = [], []
    if not external:
        obs, draws, sizes = bootstrap_cells(means.reshape(expected, -1), labels, n=n_boot, seed=0)
        quality = {}
        for q in (0, 1):
            cells = [key for key in sizes if key.endswith('|' + str(q))]
            if cells:
                quality[q] = combine_cells(obs, draws, sizes, cells)
            required = [d + '|' + str(q) for d in ('A', 'D', 'G', 'N')]
            for name, vector in CONTRASTS.items():
                for metric_index, metric in enumerate(METRICS[:2]):
                    record = dict(quality=q, metric=metric, contrast=name, estimate=None,
                                  ci_low=None, ci_high=None, cell_counts={c: sizes.get(c, 0) for c in required},
                                  sparse=any(sizes.get(c, 0) < 10 for c in required),
                                  missing_cells=[c for c in required if c not in sizes])
                    if not record['missing_cells']:
                        point, samples = combine_cells(obs, draws, sizes, required, equal=True)
                        distribution = samples.reshape(n_boot, 4, 4)[:, :, metric_index] @ vector
                        bounds = ci(distribution)
                        record.update(estimate=float(point.reshape(4, 4)[:, metric_index] @ vector),
                                      ci_low=float(bounds[0]), ci_high=float(bounds[1]))
                    standardized.append(record)
        if len(quality) == 2:
            # Positive gap reduction means greater improvement in bad than good images.
            point = (quality[1][0] - quality[0][0]).reshape(4, 4)
            samples = (quality[1][1] - quality[0][1]).reshape(n_boot, 4, 4)
            for name, vector in CONTRASTS.items():
                for metric_index, metric in enumerate(METRICS[:2]):
                    bounds = ci(samples[:, :, metric_index] @ vector)
                    gaps.append(dict(contrast=name, metric=metric,
                        estimate=float(point[:, metric_index] @ vector),
                        ci_low=float(bounds[0]), ci_high=float(bounds[1])))
    return dict(dataset=dataset, status='PROSPECTIVE_EXTERNAL' if external else 'EXPLORATORY',
        n_images=expected, n_seeds=3, seed_order=[23, 42, 7], arm_order=list(ARMS),
        descriptive=descriptive, effects=effects, primary=primary,
        quality_gap_reduction=gaps, disease_standardized=standardized,
        bootstrap_replicates=n_boot, sign_flip_replicates=n_perm if external else 0,
        uncertainty='Pointwise conditional image CIs; training-run uncertainty and patient independence unresolved')
