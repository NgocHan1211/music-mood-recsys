"""Validation-only ALS ablation with features computed after the split.

Artist metadata is not in the supplied CSVs. These transparent proxy features
are not a reconstruction of Thy's unpublished preprocessing implementation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .models import ALS, Popularity
from .run_real_taste import load_processed, selected_users_from_train, make_truth
from .evaluate import evaluate


def split_train(frame, seed, ratio=.15):
    rng = np.random.default_rng(seed)
    train_indices, val_indices = [], []
    for _, group in frame.groupby('user_id', sort=True):
        order = rng.permutation(group.index.to_numpy())
        n_val = max(1, int(len(order) * ratio))
        if len(order) <= n_val:
            raise ValueError('Each user must have at least two interactions')
        val_indices.extend(order[:n_val])
        train_indices.extend(order[n_val:])
    return frame.loc[train_indices].copy().reset_index(drop=True), frame.loc[val_indices].copy().reset_index(drop=True)


def train_features(frame):
    x = frame[['user_id', 'track_id', 'playcount']].copy()
    # Fixed bounds rather than normalizing from the held-out data.
    x['frequency'] = np.log1p(x.playcount.clip(upper=60)) / np.log1p(60)
    x['user_rank'] = x.groupby('user_id').playcount.rank(method='average', pct=True)
    track_mean = x.groupby('track_id').playcount.transform('mean')
    # A ratio of 2 or more is mapped to 1; this is an explicit experimental proxy.
    x['track_relative'] = (x.playcount / track_mean / 2).clip(0, 1)
    return x


FEATURES = {'frequency': .4, 'user_rank': .2, 'track_relative': .2}


def add_score(features, excluded=None):
    weights = {k: v for k, v in FEATURES.items() if k != excluded}
    score = sum(features[k] * weight for k, weight in weights.items()) / sum(weights.values())
    x = features[['user_id', 'track_id', 'playcount']].copy()
    x['engagement_score'] = score
    return x


def evaluate_model(model, heldout, eval_users, seed):
    truth, unknown, users = make_truth(heldout, set(model.items), eval_users, seed)
    rankings = {user: [track for track, _ in model.recommend(user, top_k=50)] for user in users}
    metrics, detail = evaluate(rankings, truth)
    metrics['excluded_unseen_item_positives_all_validation'] = unknown
    metrics['eligible_users_before_sampling'] = len(make_truth(heldout, set(model.items), 0, seed)[0])
    return metrics, detail


def paired_bootstrap(reference, candidate, seed, repeats):
    joined = reference[['user_id', 'NDCG@10']].merge(candidate[['user_id', 'NDCG@10']], on='user_id', validate='one_to_one')
    delta = joined['NDCG@10_y'].to_numpy() - joined['NDCG@10_x'].to_numpy()
    if not len(delta):
        raise ValueError('No paired evaluation users')
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(repeats)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {'n_paired_users': len(delta), 'delta_ndcg10': float(delta.mean()),
            'ci95_low': float(lo), 'ci95_high': float(hi)}


def main():
    parser = argparse.ArgumentParser(description='Validation-only engagement ablation, no test file required')
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--max-train-users', type=int, default=10000)
    parser.add_argument('--eval-users', type=int, default=2000)
    parser.add_argument('--factors', type=int, default=32)
    parser.add_argument('--iterations', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--backend', choices=['implicit', 'numpy'], default='implicit')
    args = parser.parse_args()
    if min(args.max_train_users, args.eval_users, args.factors, args.iterations, args.bootstrap) <= 0:
        parser.error('User counts, factors, iterations and bootstrap must be positive')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Output folder must be empty; choose a new --out')
    args.out.mkdir(parents=True, exist_ok=True)
    print('Reading sample from train.csv...', flush=True)
    users = selected_users_from_train(args.train, args.max_train_users, args.seed)
    train = load_processed(args.train, users)[['user_id', 'track_id', 'playcount']]
    inner, validation = split_train(train, args.seed)
    features = train_features(inner)
    config = dict(factors=args.factors, iterations=args.iterations, regularization=.1, als_alpha=10., seed=args.seed, backend=args.backend)
    variants = [('popularity', None), ('als_binary', None), ('als_log', None),
                ('proxy_full_3', None)] + [(f'proxy_without_{k}', k) for k in FEATURES]
    rows, details = [], {}
    for name, excluded in variants:
        print('Training and evaluating:', name, flush=True)
        if name == 'popularity':
            model = Popularity().fit(inner)
        elif name in ('als_binary', 'als_log'):
            model = ALS(**config, weighting=name[4:]).fit(inner)
        else:
            model = ALS(**config, weighting='engagement').fit(add_score(features, excluded))
        result, detail = evaluate_model(model, validation, args.eval_users, args.seed)
        result['model'] = name
        rows.append(result)
        details[name] = detail
        detail.to_csv(args.out / f'{name}_per_user.csv', index=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.out / 'validation_metrics.csv', index=False)
    comparisons = []
    for name in details:
        if name != 'als_binary':
            comparisons.append({'reference': 'als_binary', 'candidate': name,
                                **paired_bootstrap(details['als_binary'], details[name], args.seed, args.bootstrap)})
        if name.startswith('proxy_without_'):
            comparisons.append({'reference': 'proxy_full_3', 'candidate': name,
                                **paired_bootstrap(details['proxy_full_3'], details[name], args.seed, args.bootstrap)})
    pd.DataFrame(comparisons).to_csv(args.out / 'bootstrap_comparisons.csv', index=False)
    config.update(train_path=str(args.train.resolve()), train_users=len(users), evaluation_users=args.eval_users,
                  split='15% per user, seed fixed, remaining 85% used', features=FEATURES,
                  feature_policy='recomputed after split from inner train only', test_used=False,
                  limitations='Proxy ablation of 3 signals; artist signal unavailable; not Thy original feature formulas',
                  bootstrap_repeats=args.bootstrap, inner_rows=len(inner), validation_rows=len(validation))
    (args.out / 'manifest.json').write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')
    print(metrics[['model', 'Recall@10', 'NDCG@10', 'MAP@10', 'n_users_evaluated']].to_string(index=False))
    print('Outputs:', args.out.resolve())


if __name__ == '__main__':
    main()
