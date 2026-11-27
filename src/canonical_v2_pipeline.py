#!/usr/bin/env python3
"""Server-migrated canonical V2 pipeline.

Generated mechanically from the authoritative notebook. Numerical methods and
experiment ordering are preserved; only runtime setup, paths, and data/model
access are parameterised for a Linux server.
"""

# Load server runtime dependencies and package-relative storage


import os, sys, json, math, random, hashlib, platform, subprocess, zipfile, time, gc
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import scipy
import sentence_transformers, torch, huggingface_hub, openpyxl, psutil
from scipy import sparse
from scipy.stats import wilcoxon, binomtest, rankdata
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from huggingface_hub import hf_hub_download

_SERVER_HF_DOWNLOAD = hf_hub_download
_SERVER_DATA_MODE = os.environ.get('SAUIR_DATA_MODE', 'online')
_SERVER_DATA_DIR = Path(os.environ.get('SAUIR_DATA_DIR', '.')).resolve()


def hf_hub_download(*args, **kwargs):
    """Use exact local raw files when configured; otherwise use the public repository."""
    if _SERVER_DATA_MODE == 'local':
        filename = kwargs.get('filename')
        if filename is None and len(args) >= 2:
            filename = args[1]
        if not filename:
            raise RuntimeError('Dataset filename was not provided to the local data adapter')
        candidate = _SERVER_DATA_DIR / Path(str(filename)).name
        if not candidate.is_file():
            raise FileNotFoundError(f'Required local dataset file is missing: {candidate}')
        return str(candidate)
    return _SERVER_HF_DOWNLOAD(*args, **kwargs)
import matplotlib.pyplot as plt

_SERVER_CONFIG_PATH = Path(os.environ['SAUIR_CONFIG_PATH']).resolve()
with _SERVER_CONFIG_PATH.open('r', encoding='utf-8') as _server_config_handle:
    _SERVER_CONFIG = json.load(_server_config_handle)
_SERVER_EXPERIMENT = _SERVER_CONFIG['experiment']

RUN_ID = os.environ['SAUIR_RUN_ID']
OUT = Path(os.environ['SAUIR_OUTPUT_DIR']).resolve()
OUT.mkdir(parents=True, exist_ok=True)

RUN_SEED = int(_SERVER_EXPERIMENT['seed'])
RATIOS = [int(value) for value in _SERVER_EXPERIMENT['ratios']]
TEXT_FRACTIONS = [float(value) for value in _SERVER_EXPERIMENT['text_fractions']]
K = int(_SERVER_EXPERIMENT['top_k'])
N_NEG = int(_SERVER_EXPERIMENT['negative_candidates'])
BOOTSTRAP_ITERATIONS = int(_SERVER_EXPERIMENT['bootstrap_iterations'])
SBERT_NAME = os.environ['SAUIR_SBERT_NAME']
MAX_RECORDS = int(_SERVER_CONFIG['data']['max_records_per_category'])
SOURCE_SNAPSHOTS = []
RUNTIME_LOG = []
PIPELINE_START = time.perf_counter()

random.seed(RUN_SEED)
np.random.seed(RUN_SEED)
torch.manual_seed(RUN_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RUN_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def log_runtime(stage, started):
    elapsed = time.perf_counter() - started
    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
    gpu_mb = (torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
    RUNTIME_LOG.append({'stage':stage, 'seconds':elapsed, 'rss_mb':rss_mb, 'gpu_peak_mb':gpu_mb})
    print(f'{stage}: {elapsed:.2f}s; RSS={rss_mb:.1f}MB; GPU peak={gpu_mb:.1f}MB')

environment = {
    'run_id': RUN_ID, 'python': sys.version, 'platform': platform.platform(),
    'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
    'sklearn': sklearn.__version__, 'sentence_transformers': sentence_transformers.__version__,
    'torch': torch.__version__, 'huggingface_hub': huggingface_hub.__version__,
    'openpyxl': openpyxl.__version__, 'psutil': psutil.__version__,
    'sbert_model': SBERT_NAME, 'run_seed': RUN_SEED,
    'history_policy': 'deterministic most-recent nested subsets',
    'bootstrap_iterations': BOOTSTRAP_ITERATIONS, 'max_records': MAX_RECORDS,
    'device': str(DEVICE), 'cuda_available': torch.cuda.is_available(),
}
(OUT / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
print('Persistent output directory:', OUT)
print('Training/evaluation device:', DEVICE)

# Core deterministic data and evaluation functions
def save_csv(df, name):
    path = OUT / name
    df.to_csv(path, index=False)
    return path


def safe_text(x, limit=1000):
    text = str(x).strip()
    return (text if text else 'empty text')[:limit]


def minmax(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    lo, hi = np.nanmin(x), np.nanmax(x)
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def rank_items(items, scores):
    # Primary score descending; deterministic item-ID ascending tie break.
    items = np.asarray(items, dtype=str)
    order = np.lexsort((items, -np.asarray(scores, dtype=float)))
    return items[order].tolist()


def metrics_at_10(ranked, truth):
    top = ranked[:K]
    if truth not in top:
        return 0, 0.0, 0.0
    rank = top.index(truth) + 1
    return 1, 1.0 / rank, 1.0 / np.log2(rank + 1)


def read_amazon_category(filename, max_records=MAX_RECORDS):
    path = hf_hub_download(
        repo_id='McAuley-Lab/Amazon-Reviews-2023',
        filename=f'raw/review_categories/{filename}.jsonl', repo_type='dataset')
    rows = []; prefix_hash = hashlib.sha256(); counters = {'source_records_read':0, 'valid_required_fields':0,
                            'review_length_ge_5':0, 'positive_rating_ge_4':0}
    with open(path, encoding='utf-8') as fh:
        for i, line in enumerate(fh):
            if i >= max_records:
                break
            prefix_hash.update(line.encode('utf-8'))
            counters['source_records_read'] += 1
            try:
                x = json.loads(line)
                uid, iid, rating = x.get('user_id'), x.get('parent_asin'), x.get('rating')
                text = (str(x.get('title', '')) + ' ' + str(x.get('text', ''))).strip()
                if uid is None or iid is None or rating is None:
                    continue
                counters['valid_required_fields'] += 1
                if len(text.split()) < 5: continue
                counters['review_length_ge_5'] += 1
                rating = float(rating)
                if rating < 4:
                    continue
                counters['positive_rating_ge_4'] += 1
                rows.append((str(uid), str(iid), rating, text, x.get('timestamp'), i))
            except Exception:
                continue
    df = pd.DataFrame(rows, columns=['user_id','item_id','rating','review_text','timestamp','source_row'])
    df['date'] = pd.to_datetime(pd.to_numeric(df['timestamp'], errors='coerce'), unit='ms', errors='coerce')
    df = df.dropna(subset=['date']).drop(columns='timestamp').copy()
    flow = pd.DataFrame([
        {'stage':k, 'records':v, 'users':np.nan, 'items':np.nan}
        for k,v in counters.items()
    ] + [{'stage':'valid_timestamp','records':len(df),'users':df.user_id.nunique(),'items':df.item_id.nunique()}])
    SOURCE_SNAPSHOTS.append({'category_file':filename+'.jsonl','records_read':counters['source_records_read'],
                             'first_n_raw_lines_sha256':prefix_hash.hexdigest()})
    return df, flow


def filter_all_beauty(raw):
    flow = []
    def mark(stage, df):
        flow.append({'stage': stage, 'records': len(df), 'users': df.user_id.nunique(),
                     'items': df.item_id.nunique()})
    mark('positive_clean_records', raw)
    counts = raw.user_id.value_counts()
    df = raw[raw.user_id.isin(counts[counts >= 3].index)].copy()
    mark('after_first_user_min_3', df)
    counts = df.item_id.value_counts()
    df = df[df.item_id.isin(counts[counts >= 2].index)].copy()
    mark('after_item_min_2_users', df)
    counts = df.user_id.value_counts()
    df = df[df.user_id.isin(counts[counts >= 3].index)].copy()
    mark('after_second_user_min_3', df)
    assert df.groupby('user_id').size().min() >= 3
    return df, pd.DataFrame(flow)


def temporal_split(df):
    df = df.sort_values(['user_id','date','source_row'], kind='mergesort')
    train = df.groupby('user_id', group_keys=False).head(-1).copy()
    test = df.groupby('user_id', group_keys=False).tail(1).copy()
    assert train.user_id.nunique() == test.user_id.nunique()
    assert train.groupby('user_id').size().min() >= 2
    return train.reset_index(drop=True), test.reset_index(drop=True)


def retained_histories(train):
    """Create deterministic, nested, most-recent pre-test history subsets.

    This matches the manuscript's chronological intervention and ensures that
    every smaller retained set is a subset of every larger retained set.
    """
    ordered = train.sort_values(['user_id','date','source_row'], kind='mergesort').copy()
    result, rows = {}, []
    for ratio in RATIOS:
        parts = []
        for uid, group in ordered.groupby('user_id', sort=True):
            n = max(1, int(math.ceil(len(group) * ratio / 100.0)))
            parts.append(group.tail(n))
        out = pd.concat(parts, ignore_index=True).sort_values(
            ['user_id','date','source_row'], kind='mergesort').reset_index(drop=True)
        result[ratio] = out
        counts = out.groupby('user_id').size()
        rows.append({'ratio': ratio, 'records': len(out), 'users': out.user_id.nunique(),
                     'mean_reviews': counts.mean(), 'median_reviews': counts.median(),
                     'min_reviews': counts.min(), 'max_reviews': counts.max(),
                     'users_1_review': int((counts == 1).sum()),
                     'users_2plus': int((counts >= 2).sum()),
                     'users_3plus': int((counts >= 3).sum())})
    assert len(result[100]) == len(train)
    for large, small in zip(RATIOS[:-1], RATIOS[1:]):
        large_pairs = set(zip(result[large].user_id.astype(str), result[large].source_row.astype(int)))
        small_pairs = set(zip(result[small].user_id.astype(str), result[small].source_row.astype(int)))
        assert small_pairs.issubset(large_pairs), f'Non-nested histories: {small} not subset of {large}'
    return result, pd.DataFrame(rows)


def build_candidates(train, test, item_pool):
    pool = sorted(map(str, item_pool)); pool_set = set(pool)
    seen = train.groupby('user_id').item_id.apply(lambda x: set(map(str, x))).to_dict()
    rng = np.random.default_rng(RUN_SEED)
    rows, excluded = [], []
    for row in test.sort_values('user_id').itertuples():
        uid, truth = str(row.user_id), str(row.item_id)
        reason = None
        if truth not in pool_set: reason = 'true_item_not_in_training_pool'
        elif truth in seen.get(uid, set()): reason = 'true_item_already_seen'
        else:
            negative_pool = sorted(pool_set - seen.get(uid, set()) - {truth})
            if len(negative_pool) < N_NEG: reason = 'fewer_than_99_negatives'
        if reason:
            excluded.append({'user_id': uid, 'true_item': truth, 'reason': reason})
            continue
        negatives = rng.choice(negative_pool, N_NEG, replace=False).tolist()
        candidates = [truth] + negatives
        assert len(candidates) == 100 and len(set(candidates)) == 100
        rows.append({'user_id': uid, 'true_item': truth, 'candidate_items': '||'.join(candidates)})
    candidates = pd.DataFrame(rows)
    candidates = candidates.sample(frac=1, random_state=RUN_SEED).reset_index(drop=True)
    n_val = max(80, int(len(candidates) * 0.30))
    return candidates, candidates.iloc[:n_val].copy(), candidates.iloc[n_val:].copy(), pd.DataFrame(excluded)


def add_review_weights(df):
    x = df.sort_values(['user_id','date','source_row']).reset_index(drop=True).copy()
    x['group_size'] = x.groupby('user_id').user_id.transform('size')
    x['recency_rank'] = x.groupby('user_id').cumcount() + 1
    x['rating_weight'] = x.rating / 5.0
    x['recency_weight'] = 0.5 + 0.5 * x.recency_rank / x.group_size
    x['length_weight'] = x.review_text.map(lambda t: min(max(len(str(t).split()) / 50.0, 0.5), 1.0))
    x['final_weight'] = 0.4*x.rating_weight + 0.4*x.recency_weight + 0.2*x.length_weight
    return x


def build_global_models(profile_df, item_pool, sbert_model):
    pool = sorted(map(str, item_pool))
    profiles = profile_df.groupby('item_id').review_text.apply(lambda x: ' '.join(x.astype(str).unique())).to_dict()
    texts = [safe_text(profiles.get(i, '')) for i in pool]
    assert all(t.strip() for t in texts)
    vectorizer = TfidfVectorizer(stop_words='english', max_features=12000, min_df=1)
    item_tfidf = normalize(vectorizer.fit_transform(texts))
    item_sbert = sbert_model.encode(texts, batch_size=64, convert_to_numpy=True,
                                    normalize_embeddings=True, show_progress_bar=True)
    item_index = {item:i for i,item in enumerate(pool)}
    popularity = profile_df.item_id.value_counts().to_dict()

    # ItemCF from pre-test interactions only.
    users = sorted(profile_df.user_id.astype(str).unique())
    user_index = {u:i for i,u in enumerate(users)}
    coo = sparse.coo_matrix((np.ones(len(profile_df)),
        ([item_index[i] for i in profile_df.item_id.astype(str)],
         [user_index[u] for u in profile_df.user_id.astype(str)])),
        shape=(len(pool),len(users))).tocsr()
    coo.data[:] = 1.0
    item_user = normalize(coo, norm='l2', axis=1)
    cf_sim = (item_user @ item_user.T).tocsr()
    return {'pool':pool,'index':item_index,'vectorizer':vectorizer,'item_tfidf':item_tfidf,
            'item_sbert':item_sbert,'popularity':popularity,'cf_sim':cf_sim}


def build_ratio_resource(df, global_model, sbert_model):
    x = add_review_weights(df)
    vec = global_model['vectorizer']; idx = global_model['index']
    review_texts = [safe_text(t) for t in x.review_text]
    review_tfidf = vec.transform(review_texts)
    review_sbert = sbert_model.encode(review_texts, batch_size=64, convert_to_numpy=True,
                                      normalize_embeddings=True, show_progress_bar=True)
    plain, weighted_tfidf, weighted_sbert = {}, {}, {}
    for uid, g in x.groupby('user_id'):
        rows = g.index.to_numpy(); w = g.final_weight.to_numpy(float)
        plain[str(uid)] = normalize(vec.transform([safe_text(' '.join(g.review_text.astype(str))) ]))
        avg = review_tfidf[rows].multiply(w[:,None]).sum(axis=0) / w.sum()
        weighted_tfidf[str(uid)] = normalize(sparse.csr_matrix(avg))
        uv = np.average(review_sbert[rows], axis=0, weights=w)
        weighted_sbert[str(uid)] = uv / max(np.linalg.norm(uv), 1e-12)
    return {'df':x, 'history':x.groupby('user_id').item_id.apply(lambda v:set(map(str,v))).to_dict(),
            'plain_tfidf':plain, 'weighted_tfidf':weighted_tfidf,
            'weighted_sbert':weighted_sbert, 'review_sbert':review_sbert}


def base_scores(uid, items, resource, model):
    uid = str(uid); items = list(map(str,items)); indices = np.array([model['index'][i] for i in items])
    pop = minmax([model['popularity'].get(i,0) for i in items])
    plain = resource['plain_tfidf'].get(uid)
    tfidf = minmax(plain.dot(model['item_tfidf'][indices].T).toarray().ravel()) if plain is not None else np.zeros(len(items))
    wt = resource['weighted_tfidf'].get(uid)
    sauir_tfidf = minmax(wt.dot(model['item_tfidf'][indices].T).toarray().ravel()) if wt is not None else np.zeros(len(items))
    ws = resource['weighted_sbert'].get(uid)
    sbert_score = minmax(model['item_sbert'][indices].dot(ws)) if ws is not None else np.zeros(len(items))
    hist_indices = [model['index'][i] for i in resource['history'].get(uid,set()) if i in model['index']]
    if hist_indices:
        matrix = model['cf_sim'][indices][:,hist_indices].toarray()
        n = min(20, matrix.shape[1])
        cf = minmax(np.sort(matrix, axis=1)[:,-n:].mean(axis=1))
    else:
        cf = np.zeros(len(items))
    return {'pop':pop,'tfidf':tfidf,'sauir_tfidf':sauir_tfidf,'sbert':sbert_score,'cf':cf}


def candidate_cache(candidate_df, resources, model):
    cache = {}
    for ratio in RATIOS:
        for row in candidate_df.itertuples():
            items = row.candidate_items.split('||')
            cache[(ratio,str(row.user_id))] = (items, base_scores(row.user_id,items,resources[ratio],model))
    return cache


def score_method(method, scores, sbert_alpha, weights):
    if method == 'Popularity': return scores['pop']
    if method == 'TF-IDF Text Similarity': return scores['tfidf']
    if method == 'SAUIR-Fusion': return 0.8*scores['sauir_tfidf'] + 0.2*scores['pop']
    if method == 'SAUIR-SBERT-Fusion': return sbert_alpha*scores['sbert'] + (1-sbert_alpha)*scores['pop']
    if method == 'ItemCF': return scores['cf']
    if method == 'SAUIR-Hybrid': return weights['semantic']*scores['sbert'] + weights['cf']*scores['cf'] + weights['popularity']*scores['pop']
    raise ValueError(method)


def tune(validation_df, cache):
    alpha_rows=[]
    for alpha in np.arange(.1,1.0,.1):
        vals=[]
        for ratio in RATIOS:
            for r in validation_df.itertuples():
                items,s=cache[(ratio,str(r.user_id))]
                vals.append(metrics_at_10(rank_items(items,alpha*s['sbert']+(1-alpha)*s['pop']),r.true_item))
        alpha_rows.append({'alpha':alpha,'Hit@10':np.mean([v[0] for v in vals]),'MRR@10':np.mean([v[1] for v in vals]),'NDCG@10':np.mean([v[2] for v in vals])})
    alpha_df=pd.DataFrame(alpha_rows)
    best_alpha=float(alpha_df.sort_values(['NDCG@10','Hit@10','MRR@10'],ascending=False).iloc[0].alpha)
    weight_rows=[]
    for sem in np.arange(.3,.81,.1):
        for cf in np.arange(0,.41,.1):
            pop=round(1-sem-cf,10)
            if pop < 0 or pop > .5: continue
            vals=[]
            for ratio in RATIOS:
                for r in validation_df.itertuples():
                    items,s=cache[(ratio,str(r.user_id))]
                    final=sem*s['sbert']+cf*s['cf']+pop*s['pop']
                    vals.append(metrics_at_10(rank_items(items,final),r.true_item))
            weight_rows.append({'semantic':sem,'cf':cf,'popularity':pop,'Hit@10':np.mean([v[0] for v in vals]),'MRR@10':np.mean([v[1] for v in vals]),'NDCG@10':np.mean([v[2] for v in vals])})
    weight_df=pd.DataFrame(weight_rows)
    best=weight_df.sort_values(['NDCG@10','Hit@10','MRR@10'],ascending=False).iloc[0]
    return best_alpha, {'semantic':float(best.semantic),'cf':float(best.cf),'popularity':float(best.popularity)}, alpha_df, weight_df


METHODS=['Popularity','TF-IDF Text Similarity','SAUIR-Fusion','SAUIR-SBERT-Fusion','ItemCF','SAUIR-Hybrid']


def evaluate_candidates(test_df, cache, alpha, weights, dataset, protocol='fixed-candidate'):
    rows=[]
    for ratio in RATIOS:
        for r in test_df.itertuples():
            items,s=cache[(ratio,str(r.user_id))]
            for method in METHODS:
                ranked=rank_items(items,score_method(method,s,alpha,weights))
                hit,mrr,ndcg=metrics_at_10(ranked,str(r.true_item))
                rows.append({'dataset':dataset,'protocol':protocol,'ratio':ratio,'user_id':str(r.user_id),
                    'true_item':str(r.true_item),'candidate_count':len(items),'method':method,
                    'semantic_weight':weights['semantic'] if method=='SAUIR-Hybrid' else np.nan,
                    'cf_weight':weights['cf'] if method=='SAUIR-Hybrid' else np.nan,
                    'popularity_weight':weights['popularity'] if method=='SAUIR-Hybrid' else np.nan,
                    'Hit@10':hit,'MRR@10':mrr,'NDCG@10':ndcg})
    return pd.DataFrame(rows)


def aggregate_results(per_user):
    by_ratio=per_user.groupby(['dataset','protocol','ratio','method'])[['Hit@10','MRR@10','NDCG@10']].mean().reset_index()
    overall=by_ratio.groupby(['dataset','protocol','method'])[['Hit@10','MRR@10','NDCG@10']].mean().reset_index()
    severe=by_ratio[by_ratio.ratio.isin([30,10])].groupby(['dataset','protocol','method'])[['Hit@10','MRR@10','NDCG@10']].mean().reset_index()
    return by_ratio,overall,severe



def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        value = min(1.0, (m-rank) * p[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def rank_biserial(diff):
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.abs(diff) > 1e-15]
    if len(diff) == 0:
        return 0.0
    ranks = rankdata(np.abs(diff), method='average')
    w_pos = ranks[diff > 0].sum()
    w_neg = ranks[diff < 0].sum()
    return float((w_pos - w_neg) / (w_pos + w_neg))


def paired_bootstrap_difference(a, b, seed):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    diff = a-b; rng = np.random.default_rng(seed)
    boots = np.empty(BOOTSTRAP_ITERATIONS, dtype=float)
    for i in range(BOOTSTRAP_ITERATIONS):
        idx = rng.integers(0, len(diff), len(diff))
        boots[i] = diff[idx].mean()
    return float(np.percentile(boots,2.5)), float(np.percentile(boots,97.5)), float(np.std(boots,ddof=1))


def paired_test_table(per_user, comparison_method='SAUIR-Hybrid', condition_col='ratio'):
    """Exact paired tests with Holm correction.

    Hit@10 uses exact McNemar for an individual ratio because its user-level
    observations are binary. Aggregated scenarios use paired Wilcoxon because
    each user's value is an average across ratios. MRR/NDCG use Wilcoxon.
    """
    metrics = ['Hit@10','MRR@10','NDCG@10']
    rows = []
    conditions = sorted(per_user[condition_col].dropna().unique(), reverse=True)
    scenario_defs = [(f'{condition_col}={v}', [v], True) for v in conditions]
    if condition_col == 'ratio':
        scenario_defs += [('overall', RATIOS, False), ('severe', [30,10], False)]
    for scenario, values, individual_binary in scenario_defs:
        data = per_user[per_user[condition_col].isin(values)]
        user_avg = data.groupby(['user_id','method'])[metrics].mean().reset_index()
        baselines = sorted(m for m in user_avg.method.unique() if m != comparison_method)
        pivoted = {metric:user_avg.pivot(index='user_id',columns='method',values=metric) for metric in metrics}
        for baseline in baselines:
            for metric in metrics:
                p = pivoted[metric][[comparison_method,baseline]].dropna()
                a = p[comparison_method].to_numpy(float); b = p[baseline].to_numpy(float)
                diff = a-b
                if metric == 'Hit@10' and individual_binary:
                    n10 = int(np.sum((a==1)&(b==0))); n01 = int(np.sum((a==0)&(b==1)))
                    discordant = n10+n01
                    pval = 1.0 if discordant == 0 else float(binomtest(min(n10,n01),discordant,0.5,alternative='two-sided').pvalue)
                    test_name='Exact McNemar'; statistic=float(min(n10,n01)); effect=float(diff.mean())
                    effect_name='paired risk difference'; extra={'discordant_10':n10,'discordant_01':n01}
                else:
                    if np.allclose(diff,0): statistic,pval=0.0,1.0
                    else:
                        z=wilcoxon(a,b,zero_method='wilcox',alternative='two-sided',method='auto')
                        statistic,pval=float(z.statistic),float(z.pvalue)
                    test_name='Paired Wilcoxon'; effect=rank_biserial(diff)
                    effect_name='rank-biserial correlation'; extra={'discordant_10':np.nan,'discordant_01':np.nan}
                lo,hi,se=paired_bootstrap_difference(a,b,RUN_SEED+len(rows))
                rows.append({'scenario':scenario,'condition_col':condition_col,
                    'comparison':f'{comparison_method} vs {baseline}','comparison_method':comparison_method,
                    'baseline':baseline,'metric':metric,'n_users':len(a),'test':test_name,
                    'statistic':statistic,'raw_p':pval,'comparison_mean':a.mean(),'baseline_mean':b.mean(),
                    'mean_difference':diff.mean(),'difference_ci_2.5':lo,'difference_ci_97.5':hi,
                    'difference_bootstrap_se':se,'effect_size':effect,'effect_size_name':effect_name,**extra})
    out = pd.DataFrame(rows)
    out['holm_p'] = np.nan
    for _, idx in out.groupby(['scenario','metric']).groups.items():
        out.loc[idx,'holm_p'] = holm_adjust(out.loc[idx,'raw_p'].to_numpy(float))
    out['significant_holm_0.05'] = out.holm_p < .05
    return out


def statistical_outputs(per_user, comparison_method='SAUIR-Hybrid'):
    metrics=['Hit@10','MRR@10','NDCG@10']; rng=np.random.default_rng(RUN_SEED)
    ci_rows=[]
    for scenario, ratios in [('overall',RATIOS),('severe',[30,10])]:
        data=per_user[per_user.ratio.isin(ratios)]
        user_avg=data.groupby(['user_id','method'])[metrics].mean().reset_index()
        for method in sorted(user_avg.method.unique()):
            md=user_avg[user_avg.method==method].sort_values('user_id')
            for metric in metrics:
                values=md[metric].to_numpy(float); boots=[]
                for _ in range(BOOTSTRAP_ITERATIONS):
                    boots.append(values[rng.integers(0,len(values),len(values))].mean())
                ci_rows.append({'scenario':scenario,'method':method,'metric':metric,'mean':values.mean(),
                    'ci_2.5':np.percentile(boots,2.5),'ci_97.5':np.percentile(boots,97.5),
                    'bootstrap_se':np.std(boots,ddof=1),'n_users':len(values)})
    return pd.DataFrame(ci_rows), paired_test_table(per_user,comparison_method,'ratio')

# All Beauty data construction and primary fixed-candidate experiment
stage_started=time.perf_counter()
raw_beauty, beauty_source_flow = read_amazon_category('All_Beauty')
beauty, beauty_flow = filter_all_beauty(raw_beauty)
beauty_flow = pd.concat([beauty_source_flow, beauty_flow], ignore_index=True)
beauty_train, beauty_test = temporal_split(beauty)
beauty_sparse, beauty_history_diag = retained_histories(beauty_train)
beauty_pool = sorted(beauty_train.item_id.unique())
beauty_candidates, beauty_val, beauty_final, beauty_excluded = build_candidates(beauty_train, beauty_test, beauty_pool)

save_csv(raw_beauty,'all_beauty_positive_clean_first_200k.csv')
save_csv(beauty,'all_beauty_filtered.csv'); save_csv(beauty_flow,'all_beauty_filtering_flow.csv')
save_csv(beauty_train,'all_beauty_train_pretest.csv'); save_csv(beauty_test,'all_beauty_heldout_test.csv')
for ratio,df in beauty_sparse.items(): save_csv(df,f'all_beauty_retained_{ratio}.csv')
save_csv(beauty_history_diag,'all_beauty_history_diagnostics.csv')
save_csv(beauty_candidates,'all_beauty_fixed_candidates_605_stage.csv')
save_csv(beauty_val,'all_beauty_validation_candidates.csv'); save_csv(beauty_final,'all_beauty_final_test_candidates.csv')
save_csv(beauty_excluded,'all_beauty_candidate_exclusions.csv')

assert beauty.groupby('user_id').size().min() >= 3
assert beauty_train.groupby('user_id').size().min() >= 2
assert len(beauty_sparse[100]) == len(beauty_train)
print('All Beauty:',len(beauty),'filtered rows;',beauty.user_id.nunique(),'users;',len(beauty_pool),'training items')
print('Candidate eligible / validation / final test:',len(beauty_candidates),len(beauty_val),len(beauty_final))

sbert_model=SentenceTransformer(SBERT_NAME)
beauty_model=build_global_models(beauty_train,beauty_pool,sbert_model)
beauty_resources={r:build_ratio_resource(beauty_sparse[r],beauty_model,sbert_model) for r in RATIOS}
beauty_cache=candidate_cache(beauty_candidates,beauty_resources,beauty_model)
beauty_alpha,beauty_weights,beauty_alpha_grid,beauty_weight_grid=tune(beauty_val,beauty_cache)
save_csv(beauty_alpha_grid,'all_beauty_validation_sbert_alpha_grid.csv')
save_csv(beauty_weight_grid,'all_beauty_validation_hybrid_weight_grid.csv')
(OUT/'all_beauty_selected_parameters.json').write_text(json.dumps({'sbert_alpha':beauty_alpha,'hybrid_weights':beauty_weights},indent=2))
print('Validation-selected parameters:',beauty_alpha,beauty_weights)

beauty_fixed_user=evaluate_candidates(beauty_final,beauty_cache,beauty_alpha,beauty_weights,'All Beauty')
fixed_by_ratio,fixed_overall,fixed_severe=aggregate_results(beauty_fixed_user)
fixed_ci,fixed_tests=statistical_outputs(beauty_fixed_user)
save_csv(beauty_fixed_user,'all_beauty_fixed_candidate_per_user.csv')
save_csv(fixed_by_ratio,'all_beauty_fixed_candidate_by_ratio.csv'); save_csv(fixed_overall,'all_beauty_fixed_candidate_overall.csv')
save_csv(fixed_severe,'all_beauty_fixed_candidate_severe.csv'); save_csv(fixed_ci,'all_beauty_fixed_candidate_bootstrap_ci.csv')
save_csv(fixed_tests,'all_beauty_fixed_candidate_paired_tests_holm.csv')
display(fixed_overall)

log_runtime('All Beauty primary fixed-candidate experiment',stage_started)

# Complete-pool ranking on the same final-test users and frozen parameters
stage_started=time.perf_counter()
full_seen=beauty_train.groupby('user_id').item_id.apply(lambda x:set(map(str,x))).to_dict()
rows=[]
for ratio in RATIOS:
    for r in beauty_final.itertuples():
        uid,truth=str(r.user_id),str(r.true_item)
        items=[i for i in beauty_model['pool'] if i not in full_seen.get(uid,set()) or i==truth]
        s=base_scores(uid,items,beauty_resources[ratio],beauty_model)
        for method in METHODS:
            ranked=rank_items(items,score_method(method,s,beauty_alpha,beauty_weights))
            hit,mrr,ndcg=metrics_at_10(ranked,truth)
            rows.append({'dataset':'All Beauty','protocol':'complete-pool ranking','ratio':ratio,'user_id':uid,
                'true_item':truth,'candidate_count':len(items),'method':method,'Hit@10':hit,'MRR@10':mrr,'NDCG@10':ndcg})
beauty_full_user=pd.DataFrame(rows)
full_by_ratio,full_overall,full_severe=aggregate_results(beauty_full_user)
full_ci,full_tests=statistical_outputs(beauty_full_user)
save_csv(beauty_full_user,'all_beauty_complete_pool_per_user.csv')
save_csv(full_by_ratio,'all_beauty_complete_pool_by_ratio.csv'); save_csv(full_overall,'all_beauty_complete_pool_overall.csv')
save_csv(full_severe,'all_beauty_complete_pool_severe.csv'); save_csv(full_ci,'all_beauty_complete_pool_bootstrap_ci.csv')
save_csv(full_tests,'all_beauty_complete_pool_paired_tests_holm.csv')
pd.DataFrame([{'mean_candidate_count':beauty_full_user.candidate_count.mean(),
               'min_candidate_count':beauty_full_user.candidate_count.min(),
               'max_candidate_count':beauty_full_user.candidate_count.max()}]).to_csv(OUT/'all_beauty_complete_pool_candidate_diagnostics.csv',index=False)
display(full_overall)

log_runtime('All Beauty complete-pool ranking',stage_started)

# Review-weight sensitivity and adaptive fusion diagnostics on the same canonical run
stage_started=time.perf_counter()
WEIGHT_SETTINGS=[('Current heuristic',.4,.4,.2),('Equal weights',1/3,1/3,1/3),
 ('Rating only',1,0,0),('Recency only',0,1,0),('Length only',0,0,1),
 ('Rating + Recency',.5,.5,0),('Rating + Length',.5,0,.5),('Recency + Length',0,.5,.5)]

def custom_user_vectors(resource, rc,tc,lc):
    x=resource['df']; embeddings=resource['review_sbert']; result={}
    for uid,g in x.groupby('user_id'):
        ids=g.index.to_numpy(); w=rc*g.rating_weight.to_numpy()+tc*g.recency_weight.to_numpy()+lc*g.length_weight.to_numpy()
        if w.sum()<=1e-12: w=np.ones(len(w))
        uv=np.average(embeddings[ids],axis=0,weights=w); result[str(uid)]=uv/max(np.linalg.norm(uv),1e-12)
    return result

sensitivity=[]
for setting,rc,tc,lc in WEIGHT_SETTINGS:
    for ratio in RATIOS:
        custom=custom_user_vectors(beauty_resources[ratio],rc,tc,lc)
        for r in beauty_final.itertuples():
            items,s=beauty_cache[(ratio,str(r.user_id))]; ids=[beauty_model['index'][i] for i in items]
            sem=minmax(beauty_model['item_sbert'][ids].dot(custom[str(r.user_id)]))
            final=beauty_weights['semantic']*sem+beauty_weights['cf']*s['cf']+beauty_weights['popularity']*s['pop']
            hit,mrr,ndcg=metrics_at_10(rank_items(items,final),str(r.true_item))
            sensitivity.append({'setting':setting,'rating_coef':rc,'recency_coef':tc,'length_coef':lc,
                'ratio':ratio,'user_id':str(r.user_id),'Hit@10':hit,'MRR@10':mrr,'NDCG@10':ndcg})
sensitivity_user=pd.DataFrame(sensitivity)
sensitivity_summary=sensitivity_user.groupby(['setting','rating_coef','recency_coef','length_coef','ratio'])[['Hit@10','MRR@10','NDCG@10']].mean().reset_index()
save_csv(sensitivity_user,'review_weight_sensitivity_per_user.csv'); save_csv(sensitivity_summary,'review_weight_sensitivity_by_ratio.csv')

def adaptive_weights(strategy,n,base):
    sem,cf,pop=base['semantic'],base['cf'],base['popularity']
    factor=1.0 if n<=1 else (.5 if n==2 else 0.0)
    if strategy=='Static-Hybrid': return sem,cf,pop
    if strategy=='Adaptive-Pop': return sem-.10*factor,cf,pop+.10*factor
    if strategy=='Adaptive-CF': return sem-.10*factor,cf+.10*factor,pop
    if strategy=='Adaptive-Balanced': return sem-.15*factor,cf+.05*factor,pop+.10*factor
    raise ValueError(strategy)

strategies=['Static-Hybrid','Adaptive-Pop','Adaptive-CF','Adaptive-Balanced']; adaptive=[]
for ratio in RATIOS:
    lengths=beauty_sparse[ratio].groupby('user_id').size().to_dict()
    for r in beauty_final.itertuples():
        items,s=beauty_cache[(ratio,str(r.user_id))]; n=int(lengths[str(r.user_id)])
        for strategy in strategies:
            sem,cf,pop=adaptive_weights(strategy,n,beauty_weights)
            final=sem*s['sbert']+cf*s['cf']+pop*s['pop']
            hit,mrr,ndcg=metrics_at_10(rank_items(items,final),str(r.true_item))
            adaptive.append({'strategy':strategy,'ratio':ratio,'user_id':str(r.user_id),'retained_history_len':n,
                'semantic_weight':sem,'cf_weight':cf,'popularity_weight':pop,'Hit@10':hit,'MRR@10':mrr,'NDCG@10':ndcg})
adaptive_user=pd.DataFrame(adaptive)
adaptive_summary=adaptive_user.groupby(['strategy','ratio'])[['Hit@10','MRR@10','NDCG@10','retained_history_len']].mean().reset_index()
save_csv(adaptive_user,'adaptive_fusion_per_user.csv'); save_csv(adaptive_summary,'adaptive_fusion_by_ratio.csv')

# Paired tests for each adaptive strategy against static, using per-user ratio averages.
adaptive_tests=[]
for scenario,rs in [('overall',RATIOS),('severe',[30,10])]:
    d=adaptive_user[adaptive_user.ratio.isin(rs)].groupby(['user_id','strategy'])[['Hit@10','MRR@10','NDCG@10']].mean().reset_index()
    for strategy in strategies[1:]:
        for metric in ['Hit@10','MRR@10','NDCG@10']:
            p=d.pivot(index='user_id',columns='strategy',values=metric).dropna(); a=p[strategy].to_numpy(); b=p['Static-Hybrid'].to_numpy()
            if np.allclose(a-b,0): stat,pv=0.0,1.0
            else:
                z=wilcoxon(a,b,zero_method='wilcox',method='auto'); stat,pv=float(z.statistic),float(z.pvalue)
            adaptive_tests.append({'scenario':scenario,'comparison':f'{strategy} vs Static-Hybrid','metric':metric,
                'n_users':len(a),'adaptive_mean':a.mean(),'static_mean':b.mean(),'mean_difference':(a-b).mean(),
                'wilcoxon_statistic':stat,'p_value':pv,'significant_0.05':pv<.05})
save_csv(pd.DataFrame(adaptive_tests),'adaptive_fusion_wilcoxon.csv')

log_runtime('Sensitivity and adaptive diagnostics',stage_started)

# Clothing cross-category replication with leakage-controlled item profiles
stage_started=time.perf_counter()
clothing_raw,clothing_source_flow=read_amazon_category('Clothing_Shoes_and_Jewelry')
counts=clothing_raw.user_id.value_counts(); clothing_pos=clothing_raw[clothing_raw.user_id.isin(counts[counts>=3].index)].copy()
eligible=sorted(clothing_pos.user_id.unique()); rng=np.random.default_rng(RUN_SEED)
selected=rng.permutation(eligible)[:min(1200,len(eligible))]
clothing_selected=clothing_pos[clothing_pos.user_id.isin(selected)].copy()
clothing_train,clothing_test_rows=temporal_split(clothing_selected)
clothing_test=clothing_test_rows[['user_id','item_id']].rename(columns={'item_id':'true_item'})

# Remove every selected user's held-out user-item pair from the external profile corpus.
heldout=set(zip(clothing_test.user_id.astype(str),clothing_test.true_item.astype(str)))
mask=[(u,i) not in heldout for u,i in zip(clothing_pos.user_id.astype(str),clothing_pos.item_id.astype(str))]
clothing_profiles=clothing_pos[np.asarray(mask)].copy(); profiled=set(clothing_profiles.item_id.astype(str))
covered=clothing_test[clothing_test.true_item.astype(str).isin(profiled)].copy()
true_items=sorted(covered.true_item.astype(str).unique()); remaining=sorted(profiled-set(true_items)); remaining=rng.permutation(remaining).tolist()
clothing_pool=(true_items+remaining)[:1547]
assert set(true_items).issubset(set(clothing_pool))
all_interactions=clothing_selected.groupby('user_id').item_id.apply(lambda x:set(map(str,x))).to_dict()
pretest_interactions=clothing_train.groupby('user_id').item_id.apply(lambda x:set(map(str,x))).to_dict()
candidate_rows=[]
for r in covered.sort_values('user_id').itertuples():
    if str(r.true_item) in pretest_interactions.get(str(r.user_id),set()):
        continue
    negpool=sorted(set(clothing_pool)-all_interactions.get(str(r.user_id),set())-{str(r.true_item)})
    if len(negpool)<N_NEG: continue
    neg=rng.choice(negpool,N_NEG,replace=False).tolist()
    candidate_rows.append({'user_id':str(r.user_id),'true_item':str(r.true_item),'candidate_items':'||'.join([str(r.true_item)]+neg)})
clothing_candidates=pd.DataFrame(candidate_rows).sample(frac=1,random_state=RUN_SEED).reset_index(drop=True)
nval=int(len(clothing_candidates)*.30); clothing_val=clothing_candidates.iloc[:nval].copy(); clothing_final=clothing_candidates.iloc[nval:].copy()
clothing_sparse,clothing_hist_diag=retained_histories(clothing_train)

save_csv(clothing_raw,'clothing_positive_clean_first_200k.csv'); save_csv(clothing_pos,'clothing_eligible_positive.csv')
save_csv(clothing_source_flow,'clothing_source_filtering_flow.csv')
save_csv(clothing_selected,'clothing_selected_1200.csv'); save_csv(clothing_train,'clothing_train_pretest.csv')
save_csv(clothing_profiles,'clothing_item_profiles_no_heldout_pairs.csv'); save_csv(clothing_candidates,'clothing_fixed_candidates.csv')
save_csv(clothing_val,'clothing_validation_candidates.csv'); save_csv(clothing_final,'clothing_final_test_candidates.csv')
save_csv(clothing_hist_diag,'clothing_history_diagnostics.csv')
for ratio,df in clothing_sparse.items(): save_csv(df,f'clothing_retained_{ratio}.csv')
pd.DataFrame([{'selected_users':clothing_selected.user_id.nunique(),'covered_candidate_users':len(clothing_candidates),
               'validation_users':len(clothing_val),'final_test_users':len(clothing_final),'item_pool':len(clothing_pool)}]).to_csv(OUT/'clothing_flow_summary.csv',index=False)

clothing_model=build_global_models(clothing_profiles[clothing_profiles.item_id.isin(clothing_pool)],clothing_pool,sbert_model)
clothing_resources={r:build_ratio_resource(clothing_sparse[r],clothing_model,sbert_model) for r in RATIOS}
clothing_cache=candidate_cache(clothing_candidates,clothing_resources,clothing_model)

# Static transfer uses only parameters selected on All Beauty validation.
clothing_static=evaluate_candidates(clothing_final,clothing_cache,beauty_alpha,beauty_weights,'Clothing')
save_csv(clothing_static,'clothing_static_transfer_per_user.csv')
cs_ratio,cs_overall,cs_severe=aggregate_results(clothing_static)
save_csv(cs_ratio,'clothing_static_transfer_by_ratio.csv'); save_csv(cs_overall,'clothing_static_transfer_overall.csv'); save_csv(cs_severe,'clothing_static_transfer_severe.csv')

# Category-specific parameters are selected only on Clothing validation.
clothing_alpha,clothing_weights,clothing_alpha_grid,clothing_weight_grid=tune(clothing_val,clothing_cache)
save_csv(clothing_alpha_grid,'clothing_validation_sbert_alpha_grid.csv'); save_csv(clothing_weight_grid,'clothing_validation_hybrid_weight_grid.csv')
(OUT/'clothing_selected_parameters.json').write_text(json.dumps({'sbert_alpha':clothing_alpha,'hybrid_weights':clothing_weights},indent=2))
clothing_tuned=evaluate_candidates(clothing_final,clothing_cache,clothing_alpha,clothing_weights,'Clothing')
save_csv(clothing_tuned,'clothing_category_tuned_per_user.csv')
ct_ratio,ct_overall,ct_severe=aggregate_results(clothing_tuned)
save_csv(ct_ratio,'clothing_category_tuned_by_ratio.csv'); save_csv(ct_overall,'clothing_category_tuned_overall.csv'); save_csv(ct_severe,'clothing_category_tuned_severe.csv')

# Direct paired tuned-vs-static comparison for Hybrid only.
compare=pd.concat([clothing_static.assign(strategy='Static-Hybrid'),clothing_tuned.assign(strategy='Clothing-Tuned-Hybrid')])
tests=[]
for scenario,rs in [('overall',RATIOS),('severe',[30,10])]:
    d=compare[(compare.ratio.isin(rs))&(compare.method=='SAUIR-Hybrid')].groupby(['user_id','strategy'])[['Hit@10','MRR@10','NDCG@10']].mean().reset_index()
    for metric in ['Hit@10','MRR@10','NDCG@10']:
        p=d.pivot(index='user_id',columns='strategy',values=metric).dropna(); a=p['Clothing-Tuned-Hybrid'].to_numpy(); b=p['Static-Hybrid'].to_numpy()
        if np.allclose(a-b,0): stat,pv=0.0,1.0
        else:
            z=wilcoxon(a,b,zero_method='wilcox',method='auto'); stat,pv=float(z.statistic),float(z.pvalue)
        tests.append({'scenario':scenario,'metric':metric,'n_users':len(a),'tuned_mean':a.mean(),'static_mean':b.mean(),
                      'mean_difference':(a-b).mean(),'wilcoxon_statistic':stat,'p_value':pv,'significant_0.05':pv<.05})
save_csv(pd.DataFrame(tests),'clothing_tuned_vs_static_wilcoxon.csv')
print('Clothing selected / covered / validation / final:',clothing_selected.user_id.nunique(),len(clothing_candidates),len(clothing_val),len(clothing_final))
display(ct_overall)

log_runtime('Clothing cross-category replication',stage_started)

# Direct semantic-evidence degradation with fixed interactions and fixed item-side resources
stage_started=time.perf_counter()

def truncate_review(text, fraction):
    tokens=str(text).split()
    keep=max(1,int(math.ceil(len(tokens)*float(fraction))))
    return ' '.join(tokens[:keep])


def degraded_user_vectors(resource, fraction):
    """Degrade only user review text; keep interactions, review weights, item vectors fixed."""
    x=resource['df'].copy()
    truncated=[truncate_review(t,fraction) for t in x.review_text]
    embeddings=sbert_model.encode(truncated,batch_size=64,convert_to_numpy=True,
                                  normalize_embeddings=True,show_progress_bar=True)
    vectors={}
    for uid,g in x.groupby('user_id'):
        ids=g.index.to_numpy(); w=g.final_weight.to_numpy(float)
        uv=np.average(embeddings[ids],axis=0,weights=w)
        vectors[str(uid)]=uv/max(np.linalg.norm(uv),1e-12)
    return vectors


DEGRADATION_METHODS=['SBERT Text Similarity','ItemCF','SAUIR-SBERT-Fusion','SAUIR-Hybrid']
degradation_rows=[]
full_resource=beauty_resources[100]
degraded_vectors={f:degraded_user_vectors(full_resource,f) for f in TEXT_FRACTIONS}

for fraction in TEXT_FRACTIONS:
    for r in beauty_final.itertuples():
        uid,truth=str(r.user_id),str(r.true_item)
        # Fixed-candidate protocol
        items,s=beauty_cache[(100,uid)]; ids=[beauty_model['index'][i] for i in items]
        sem=minmax(beauty_model['item_sbert'][ids].dot(degraded_vectors[fraction][uid]))
        method_scores={
            'SBERT Text Similarity':sem,
            'ItemCF':s['cf'],
            'SAUIR-SBERT-Fusion':beauty_alpha*sem+(1-beauty_alpha)*s['pop'],
            'SAUIR-Hybrid':beauty_weights['semantic']*sem+beauty_weights['cf']*s['cf']+beauty_weights['popularity']*s['pop']}
        for method,score in method_scores.items():
            hit,mrr,ndcg=metrics_at_10(rank_items(items,score),truth)
            degradation_rows.append({'dataset':'All Beauty','protocol':'fixed-candidate',
                'text_fraction':fraction,'user_id':uid,'true_item':truth,'candidate_count':len(items),
                'method':method,'Hit@10':hit,'MRR@10':mrr,'NDCG@10':ndcg})

        # Complete-pool protocol with the same fixed item pool and exclusion rule
        items=[i for i in beauty_model['pool'] if i not in full_seen.get(uid,set()) or i==truth]
        s=base_scores(uid,items,full_resource,beauty_model); ids=[beauty_model['index'][i] for i in items]
        sem=minmax(beauty_model['item_sbert'][ids].dot(degraded_vectors[fraction][uid]))
        method_scores={
            'SBERT Text Similarity':sem,
            'ItemCF':s['cf'],
            'SAUIR-SBERT-Fusion':beauty_alpha*sem+(1-beauty_alpha)*s['pop'],
            'SAUIR-Hybrid':beauty_weights['semantic']*sem+beauty_weights['cf']*s['cf']+beauty_weights['popularity']*s['pop']}
        for method,score in method_scores.items():
            hit,mrr,ndcg=metrics_at_10(rank_items(items,score),truth)
            degradation_rows.append({'dataset':'All Beauty','protocol':'complete-pool ranking',
                'text_fraction':fraction,'user_id':uid,'true_item':truth,'candidate_count':len(items),
                'method':method,'Hit@10':hit,'MRR@10':mrr,'NDCG@10':ndcg})

semantic_degradation_user=pd.DataFrame(degradation_rows)
semantic_degradation_summary=semantic_degradation_user.groupby(
    ['dataset','protocol','text_fraction','method'])[['Hit@10','MRR@10','NDCG@10']].mean().reset_index()
save_csv(semantic_degradation_user,'semantic_degradation_per_user.csv')
save_csv(semantic_degradation_summary,'semantic_degradation_summary.csv')

# Relative decline from 100% text and a simple descriptive slope for each method/protocol/metric.
slope_rows=[]
for (protocol,method),g in semantic_degradation_summary.groupby(['protocol','method']):
    for metric in ['Hit@10','MRR@10','NDCG@10']:
        gg=g.sort_values('text_fraction'); x=gg.text_fraction.to_numpy(float); y=gg[metric].to_numpy(float)
        base=float(gg.loc[gg.text_fraction==1.0,metric].iloc[0])
        slope=float(np.polyfit(x,y,1)[0])
        slope_rows.append({'protocol':protocol,'method':method,'metric':metric,'full_text_value':base,
            'ten_percent_value':float(gg.loc[gg.text_fraction==.1,metric].iloc[0]),
            'relative_change_10_vs_100_pct':100*(float(gg.loc[gg.text_fraction==.1,metric].iloc[0])-base)/base if base else np.nan,
            'linear_slope_per_fraction':slope})
save_csv(pd.DataFrame(slope_rows),'semantic_degradation_slopes.csv')

for protocol,g in semantic_degradation_summary.groupby('protocol'):
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,metric in zip(axes,['Hit@10','MRR@10','NDCG@10']):
        for method,gg in g.groupby('method'):
            gg=gg.sort_values('text_fraction',ascending=False)
            ax.plot(gg.text_fraction*100,gg[metric],marker='o',linewidth=1.8,label=method)
        ax.set_xlabel('Retained review text (%)'); ax.set_ylabel(metric); ax.grid(alpha=.25)
        ax.invert_xaxis()
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
    fig.suptitle(f'Direct semantic-evidence degradation: {protocol}')
    fig.tight_layout(rect=[0,.16,1,.95])
    stem='semantic_degradation_'+protocol.replace(' ','_').replace('-','_')
    fig.savefig(OUT/f'{stem}.png',dpi=600,bbox_inches='tight')
    fig.savefig(OUT/f'{stem}.pdf',bbox_inches='tight')
    plt.close(fig)

display(semantic_degradation_summary)
log_runtime('Direct semantic-evidence degradation',stage_started)

# Validation-selected BPR-MF and LightGCN ratio-retrained interaction benchmarks
stage_started=time.perf_counter()

MODERN_GRID=[
    {'embedding_dim':32,'lr':0.01,'reg':1e-4,'epochs':80},
    {'embedding_dim':64,'lr':0.01,'reg':1e-4,'epochs':80},
    {'embedding_dim':32,'lr':0.005,'reg':1e-4,'epochs':80},
    {'embedding_dim':64,'lr':0.005,'reg':1e-4,'epochs':80},
]

class BPRMF(torch.nn.Module):
    def __init__(self,n_users,n_items,dim):
        super().__init__()
        self.user=torch.nn.Embedding(n_users,dim); self.item=torch.nn.Embedding(n_items,dim)
        torch.nn.init.normal_(self.user.weight,std=.05); torch.nn.init.normal_(self.item.weight,std=.05)
    def embeddings(self): return self.user.weight,self.item.weight


class LightGCN(torch.nn.Module):
    def __init__(self,n_users,n_items,dim,adj,layers=2):
        super().__init__(); self.n_users=n_users; self.n_items=n_items; self.layers=layers; self.adj=adj
        self.embedding=torch.nn.Embedding(n_users+n_items,dim)
        torch.nn.init.normal_(self.embedding.weight,std=.05)
    def embeddings(self):
        x=self.embedding.weight; xs=[x]
        for _ in range(self.layers): x=torch.sparse.mm(self.adj,x); xs.append(x)
        out=torch.stack(xs,dim=0).mean(dim=0)
        return out[:self.n_users],out[self.n_users:]


def interaction_indices(df,user_index,item_index):
    pairs=df[['user_id','item_id']].astype(str).drop_duplicates()
    u=np.array([user_index[x] for x in pairs.user_id],dtype=np.int64)
    i=np.array([item_index[x] for x in pairs.item_id],dtype=np.int64)
    seen={user_index[uid]:set(item_index[i] for i in g.item_id.astype(str)) for uid,g in pairs.groupby('user_id')}
    return u,i,seen


def normalized_adj(n_users,n_items,u,i,device):
    left=np.concatenate([u,n_users+i]); right=np.concatenate([n_users+i,u])
    # Each row in ``left`` is one directed edge source; counting both left and
    # right would double every degree and incorrectly scale propagation.
    deg=np.bincount(left,minlength=n_users+n_items).astype(float)
    val=1.0/np.sqrt(np.maximum(deg[left],1)*np.maximum(deg[right],1))
    idx=torch.tensor(np.vstack([left,right]),dtype=torch.long,device=device)
    values=torch.tensor(val,dtype=torch.float32,device=device)
    return torch.sparse_coo_tensor(idx,values,(n_users+n_items,n_users+n_items),device=device).coalesce()


def sample_negatives(u,seen,n_items,rng):
    neg=rng.integers(0,n_items,size=len(u),dtype=np.int64)
    bad=np.array([neg[k] in seen[int(uid)] for k,uid in enumerate(u)])
    while bad.any():
        neg[bad]=rng.integers(0,n_items,size=int(bad.sum()),dtype=np.int64)
        bad=np.array([neg[k] in seen[int(uid)] for k,uid in enumerate(u)])
    return neg


def train_modern(model_name,df,user_index,item_index,config,seed):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    u,i,seen=interaction_indices(df,user_index,item_index)
    n_users=len(user_index); n_items=len(item_index)
    if model_name=='BPR-MF': model=BPRMF(n_users,n_items,config['embedding_dim']).to(DEVICE)
    elif model_name=='LightGCN':
        adj=normalized_adj(n_users,n_items,u,i,DEVICE)
        model=LightGCN(n_users,n_items,config['embedding_dim'],adj,layers=2).to(DEVICE)
    elif model_name=='EASE^R': return train_ease_r(df,user_index,item_index,config,seed)
    elif model_name=='GF-CF': return train_gfcf(df,user_index,item_index,config,seed)
    elif model_name=='MultVAE': return train_multvae(df,user_index,item_index,config,seed)
    else: raise ValueError(model_name)
    optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'])
    order=np.arange(len(u))
    for epoch in range(config['epochs']):
        rng.shuffle(order); uu=u[order]; ii=i[order]; jj=sample_negatives(uu,seen,n_items,rng)
        total=0.0
        for start in range(0,len(uu),2048):
            ub=torch.tensor(uu[start:start+2048],dtype=torch.long,device=DEVICE)
            ib=torch.tensor(ii[start:start+2048],dtype=torch.long,device=DEVICE)
            jb=torch.tensor(jj[start:start+2048],dtype=torch.long,device=DEVICE)
            user_emb,item_emb=model.embeddings()
            pos=(user_emb[ub]*item_emb[ib]).sum(1); neg=(user_emb[ub]*item_emb[jb]).sum(1)
            reg=(user_emb[ub].pow(2).sum()+item_emb[ib].pow(2).sum()+item_emb[jb].pow(2).sum())/max(1,len(ub))
            loss=torch.nn.functional.softplus(-(pos-neg)).mean()+config['reg']*reg
            optimizer.zero_grad(); loss.backward(); optimizer.step(); total+=float(loss.detach().cpu())*len(ub)
        if not np.isfinite(total): raise RuntimeError(f'Non-finite {model_name} loss')
    model.eval()
    with torch.no_grad(): ue,ie=model.embeddings()
    return ue.detach().cpu().numpy(),ie.detach().cpu().numpy()


def evaluate_embedding_model(test_df,user_emb,item_emb,user_index,item_index,ratio,method,protocol):
    rows=[]
    seen_full=beauty_train.groupby('user_id').item_id.apply(lambda x:set(map(str,x))).to_dict()
    for r in test_df.itertuples():
        uid,truth=str(r.user_id),str(r.true_item)
        if protocol=='fixed-candidate': items=r.candidate_items.split('||')
        else: items=[x for x in beauty_model['pool'] if x not in seen_full.get(uid,set()) or x==truth]
        ids=np.array([item_index[x] for x in items]); score=item_emb[ids].dot(user_emb[user_index[uid]])
        hit,mrr,ndcg=metrics_at_10(rank_items(items,score),truth)
        rows.append({'dataset':'All Beauty','protocol':protocol,'ratio':ratio,'user_id':uid,
            'true_item':truth,'candidate_count':len(items),'method':method,'Hit@10':hit,'MRR@10':mrr,'NDCG@10':ndcg})
    return rows


# ======================================================================
# Baseline-upgrade iteration: strong top-N baselines appended while
# preserving the exact (user_emb, item_emb) contract of train_modern and
# evaluate_embedding_model (score = user_emb[u] dot item_emb[i]).
# ======================================================================


def _interaction_matrix(df, user_index, item_index):
    """Dense binary user-item interaction matrix from retained-history rows."""
    X = np.zeros((len(user_index), len(item_index)), dtype=np.float64)
    for u, i in zip(df.user_id.astype(str), df.item_id.astype(str)):
        if u in user_index and i in item_index:
            X[user_index[u], item_index[i]] = 1.0
    return X


def train_ease_r(df, user_index, item_index, config, seed):
    """EASE^R (Steck, WWW 2019): closed-form ridge item-item autoencoder.

    B = (X^T X + lam I)^{-1} (X^T X); score(u,i) = X_u dot B[:,i].
    Wrapped as user_emb = X and item_emb = B^T so the shared evaluator's
    dot product yields the exact EASE^R score.
    """
    X = _interaction_matrix(df, user_index, item_index)
    lam = float(config["lam"])
    G = X.T @ X
    n_items = G.shape[0]
    B = np.linalg.solve(G + lam * np.eye(n_items), G)
    return X.astype(np.float32), B.T.astype(np.float32)


def train_gfcf(df, user_index, item_index, config, seed):
    """GF-CF style low-rank spectral graph filter (Shen et al., SIGIR 2021 family).

    X~ = D_u^{-1/2} X D_i^{-1/2}; truncated SVD X~ ~= U_k s_k V_k^T;
    filtered scores R~ = U_k diag(s_k^{1+2a}) V_k^T.
    user_emb = U_k diag(s_k^{1+2a}); item_emb = V_k.
    """
    X = _interaction_matrix(df, user_index, item_index)
    rank = int(config["rank"])
    alpha = float(config["alpha"])
    du = X.sum(axis=1)
    di = X.sum(axis=0)
    du[du == 0] = 1.0
    di[di == 0] = 1.0
    Xn = X / np.sqrt(du)[:, None] / np.sqrt(di)[None, :]
    k = min(rank, min(Xn.shape))
    U, s, Vt = np.linalg.svd(Xn, full_matrices=False)
    U_k = U[:, :k].astype(np.float64)
    s_k = s[:k].astype(np.float64)
    Vt_k = Vt[:k, :].astype(np.float64)
    sf = np.power(s_k, 1.0 + 2.0 * alpha)
    user_emb = U_k * sf[None, :]
    item_emb = Vt_k.T
    return user_emb.astype(np.float32), item_emb.astype(np.float32)


class MultVAE(torch.nn.Module):
    def __init__(self, n_items, hidden_dim, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(n_items, hidden_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dim, 2 * latent_dim),
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, hidden_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dim, n_items),
        )

    def encode(self, x):
        h = self.encoder(x)
        return h[:, : self.latent_dim], h[:, self.latent_dim :]

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decoder(mu), mu, logvar


def train_multvae(df, user_index, item_index, config, seed):
    """MultVAE (Liang et al., WWW 2018): variational autoencoder for CF.

    Trains on the full retained-history bag-of-words. The user embedding is the
    encoder mean (mu); the item embedding is the decoder output weight with its
    bias folded into an extra constant dimension so the shared dot-product
    evaluator reproduces the decoder logits exactly.
    """
    X = _interaction_matrix(df, user_index, item_index)
    n_users, n_items = X.shape
    hidden_dim = int(config.get("hidden_dim", 600))
    latent_dim = int(config["latent_dim"])
    beta = float(config["beta"])
    lr = float(config.get("lr", 1e-3))
    epochs = int(config.get("epochs", 80))
    torch.manual_seed(int(seed))
    model = MultVAE(n_items, hidden_dim, latent_dim).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    for _ in range(epochs):
        model.train()
        recon, mu, logvar = model(Xt)
        log_softmax = torch.log_softmax(recon, dim=-1)
        nll = -(Xt * log_softmax).sum(dim=-1).mean()
        kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
        loss = nll + beta * kl
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite MultVAE loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(Xt)
        # Decoder hidden representation (after Tanh, before the final Linear);
        # its dimensionality is hidden_dim.
        h = torch.tanh(model.decoder[0](mu))
        W_out = model.decoder[-1].weight.data
        b_out = model.decoder[-1].bias.data
    # user_emb = [h, 1], item_emb = [W_out, b_out]; the dot product reproduces
    # the full decoder logits (hidden representation times output weights + bias).
    user_emb = np.concatenate(
        [h.detach().cpu().numpy(), np.ones((n_users, 1), dtype=np.float32)], axis=1
    )
    item_emb = np.concatenate(
        [W_out.detach().cpu().numpy(), b_out.detach().cpu().numpy()[:, None]], axis=1
    )
    return user_emb, item_emb


modern_users=sorted(beauty_train.user_id.astype(str).unique()); modern_items=beauty_model['pool']
modern_user_index={u:i for i,u in enumerate(modern_users)}; modern_item_index={i:j for j,i in enumerate(modern_items)}
modern_grid_rows=[]; selected_configs={}; modern_rows=[]

# Hyperparameters are selected on the 100% validation split only, then frozen across ratios.
for model_name in ['BPR-MF','LightGCN']:
    for ci,config in enumerate(MODERN_GRID):
        ue,ie=train_modern(model_name,beauty_sparse[100],modern_user_index,modern_item_index,config,RUN_SEED+1000+ci)
        vals=evaluate_embedding_model(beauty_val,ue,ie,modern_user_index,modern_item_index,100,model_name,'fixed-candidate')
        v=pd.DataFrame(vals)[['Hit@10','MRR@10','NDCG@10']].mean().to_dict()
        modern_grid_rows.append({'model':model_name,'config_id':ci,**config,**v})
    g=pd.DataFrame(modern_grid_rows); best=g[g.model==model_name].sort_values(
        ['NDCG@10','Hit@10','MRR@10'],ascending=False).iloc[0]
    selected_configs[model_name]={k:(int(best[k]) if k in ['embedding_dim','epochs'] else float(best[k]))
                                  for k in ['embedding_dim','lr','reg','epochs']}

save_csv(pd.DataFrame(modern_grid_rows),'modern_baseline_validation_grid.csv')
(OUT/'modern_baseline_selected_parameters.json').write_text(json.dumps(selected_configs,indent=2),encoding='utf-8')

for model_name,config in selected_configs.items():
    for ratio in RATIOS:
        ue,ie=train_modern(model_name,beauty_sparse[ratio],modern_user_index,modern_item_index,config,RUN_SEED+ratio+(0 if model_name=='BPR-MF' else 5000))
        modern_rows.extend(evaluate_embedding_model(beauty_final,ue,ie,modern_user_index,modern_item_index,ratio,model_name,'fixed-candidate'))
        modern_rows.extend(evaluate_embedding_model(beauty_final,ue,ie,modern_user_index,modern_item_index,ratio,model_name,'complete-pool ranking'))
        del ue,ie; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

modern_user_results=pd.DataFrame(modern_rows)
modern_summary=modern_user_results.groupby(['dataset','protocol','ratio','method'])[['Hit@10','MRR@10','NDCG@10']].mean().reset_index()
save_csv(modern_user_results,'modern_baselines_per_user.csv')
save_csv(modern_summary,'modern_baselines_by_ratio.csv')
(OUT/'modern_baseline_protocol.json').write_text(json.dumps({
    'description':'BPR-MF and LightGCN are retrained on each retained-history graph; item pool and held-out targets are fixed.',
    'interpretation':'Secondary interaction benchmark. Learned item representations vary with the ratio and are not part of the fixed-item-side semantic intervention.',
    'hyperparameter_selection':'Selected on All Beauty 100% validation users only and frozen for every ratio and final test.'},indent=2),encoding='utf-8')
display(modern_summary)
log_runtime('Modern BPR-MF and LightGCN benchmarks',stage_started)

# Unified corrected statistics, consistency gates, and manuscript-ready source tables
stage_started=time.perf_counter()

fixed_with_modern=pd.concat([beauty_fixed_user,modern_user_results[modern_user_results.protocol=='fixed-candidate']],ignore_index=True)
full_with_modern=pd.concat([beauty_full_user,modern_user_results[modern_user_results.protocol=='complete-pool ranking']],ignore_index=True)

for name,frame in [('all_beauty_fixed_candidate_with_modern',fixed_with_modern),
                   ('all_beauty_complete_pool_with_modern',full_with_modern)]:
    by_ratio,overall,severe=aggregate_results(frame)
    ci,tests=statistical_outputs(frame)
    save_csv(frame,name+'_per_user.csv'); save_csv(by_ratio,name+'_by_ratio.csv')
    save_csv(overall,name+'_overall.csv'); save_csv(severe,name+'_severe.csv')
    save_csv(ci,name+'_bootstrap_ci.csv'); save_csv(tests,name+'_paired_tests_holm.csv')

# Corrected tests for diagnostics and cross-category comparisons.
sensitivity_for_tests=sensitivity_user.rename(columns={'setting':'method'}).assign(dataset='All Beauty',protocol='review-weight sensitivity')
sensitivity_tests=paired_test_table(sensitivity_for_tests,'Current heuristic','ratio')
save_csv(sensitivity_tests,'review_weight_sensitivity_paired_tests_holm.csv')

adaptive_for_tests=adaptive_user.rename(columns={'strategy':'method'}).assign(dataset='All Beauty',protocol='adaptive fusion')
adaptive_tests_corrected=paired_test_table(adaptive_for_tests,'Static-Hybrid','ratio')
save_csv(adaptive_tests_corrected,'adaptive_fusion_paired_tests_holm.csv')

clothing_compare=(compare[compare.method=='SAUIR-Hybrid'].drop(columns='method')
                  .rename(columns={'strategy':'method'}))
clothing_corrected=paired_test_table(clothing_compare,'Clothing-Tuned-Hybrid','ratio')
save_csv(clothing_corrected,'clothing_tuned_vs_static_paired_tests_holm.csv')

degradation_tests=[]
for protocol,g in semantic_degradation_user.groupby('protocol'):
    t=paired_test_table(g,'SAUIR-Hybrid','text_fraction')
    t.insert(0,'protocol',protocol); degradation_tests.append(t)
save_csv(pd.concat(degradation_tests,ignore_index=True),'semantic_degradation_paired_tests_holm.csv')

# Hard consistency gate: the same static hybrid must have the same per-ratio output everywhere.
main=beauty_fixed_user[beauty_fixed_user.method=='SAUIR-Hybrid'].groupby('ratio')[['Hit@10','MRR@10','NDCG@10']].mean().sort_index()
sens=sensitivity_user[sensitivity_user.setting=='Current heuristic'].groupby('ratio')[['Hit@10','MRR@10','NDCG@10']].mean().sort_index()
adapt=adaptive_user[adaptive_user.strategy=='Static-Hybrid'].groupby('ratio')[['Hit@10','MRR@10','NDCG@10']].mean().sort_index()
checks=[]
for source,other in [('Current heuristic',sens),('Static-Hybrid',adapt)]:
    for ratio in main.index:
        for metric in main.columns:
            delta=float(other.loc[ratio,metric]-main.loc[ratio,metric])
            checks.append({'source':source,'ratio':ratio,'metric':metric,'main_value':main.loc[ratio,metric],
                           'comparison_value':other.loc[ratio,metric],'difference':delta,'pass':abs(delta)<1e-12})
consistency=pd.DataFrame(checks); save_csv(consistency,'canonical_result_consistency_gate.csv')
assert consistency['pass'].all(), 'Canonical result inconsistency: inspect canonical_result_consistency_gate.csv'

# Machine-readable manuscript source map; numbers must be copied only from these canonical files.
canonical_map=pd.DataFrame([
    ['Dataset statistics','all_beauty_filtering_flow.csv; all_beauty_history_diagnostics.csv'],
    ['Primary fixed-candidate results','all_beauty_fixed_candidate_with_modern_by_ratio.csv; all_beauty_fixed_candidate_with_modern_overall.csv'],
    ['Primary fixed-candidate statistics','all_beauty_fixed_candidate_with_modern_paired_tests_holm.csv'],
    ['Complete-pool results','all_beauty_complete_pool_with_modern_by_ratio.csv; all_beauty_complete_pool_with_modern_overall.csv'],
    ['Complete-pool statistics','all_beauty_complete_pool_with_modern_paired_tests_holm.csv'],
    ['Direct semantic degradation','semantic_degradation_summary.csv; semantic_degradation_paired_tests_holm.csv'],
    ['Review-weight sensitivity','review_weight_sensitivity_by_ratio.csv; review_weight_sensitivity_paired_tests_holm.csv'],
    ['Adaptive fusion','adaptive_fusion_by_ratio.csv; adaptive_fusion_paired_tests_holm.csv'],
    ['Cross-category replication','clothing_static_transfer_by_ratio.csv; clothing_category_tuned_by_ratio.csv; clothing_tuned_vs_static_paired_tests_holm.csv'],
],columns=['manuscript_scope','canonical_source_files'])
save_csv(canonical_map,'canonical_manuscript_source_map.csv')
log_runtime('Unified statistics and consistency audit',stage_started)
print('CONSISTENCY GATE PASSED: primary, sensitivity, and static adaptive hybrid results are identical.')

# Runtime, resource, and theoretical complexity report
stage_started=time.perf_counter()

RUNTIME_LOG.append({'stage':'Total pipeline before packaging','seconds':time.perf_counter()-PIPELINE_START,
                    'rss_mb':psutil.Process(os.getpid()).memory_info().rss/(1024**2),
                    'gpu_peak_mb':torch.cuda.max_memory_allocated()/(1024**2) if torch.cuda.is_available() else 0.0})
runtime_df=pd.DataFrame(RUNTIME_LOG); save_csv(runtime_df,'runtime_resource_log.csv')

complexity=pd.DataFrame([
    ['SBERT item encoding','offline','O(I * encoder_cost)','Fixed across retained-history ratios'],
    ['Weighted user semantic vector','online/profile update','O(R_u * d)','R_u retained reviews, d embedding size'],
    ['ItemCF precomputation','offline','Sparse item-user multiplication','Fixed in the controlled SAUIR intervention'],
    ['Candidate-wise SAUIR scoring','online','O(C*d + C*N_cf)','C candidates and ItemCF neighborhood N_cf'],
    ['Complete-pool SAUIR ranking','online','O(I*d + I*N_cf + I log K)','I fixed catalog items'],
    ['BPR-MF','training','O(E * |D| * d)','Ratio-retrained secondary benchmark'],
    ['LightGCN','training','O(E * (|D|*d*L))','L propagation layers; ratio-retrained secondary benchmark'],
],columns=['component','phase','complexity','scope_note'])
save_csv(complexity,'computational_complexity.csv')
display(runtime_df)

# Build traceability manifest, verify every file, and create the final non-empty ZIP
mapping=pd.DataFrame([
 ['Main dataset table','all_beauty_filtering_flow.csv; all_beauty_history_diagnostics.csv','Canonical preprocessing and history diagnostics'],
 ['Primary fixed-candidate tables','all_beauty_fixed_candidate_with_modern_*.csv','Primary results including BPR-MF and LightGCN'],
 ['Primary statistical tables','all_beauty_fixed_candidate_with_modern_paired_tests_holm.csv','Exact McNemar/Wilcoxon, Holm, effect sizes, paired bootstrap'],
 ['Complete-pool tables','all_beauty_complete_pool_with_modern_*.csv','Complete-pool results including modern baselines'],
 ['Semantic degradation','semantic_degradation_*.csv; semantic_degradation_*.png; semantic_degradation_*.pdf','Direct fixed-interaction text-evidence degradation'],
 ['Review-weight sensitivity','review_weight_sensitivity_*.csv','Same canonical run and corrected paired tests'],
 ['Adaptive fusion','adaptive_fusion_*.csv','Same canonical run and corrected paired tests'],
 ['Cross-category replication','clothing_*','Static transfer, validation-only tuning, corrected paired tests'],
 ['Complexity and resources','runtime_resource_log.csv; computational_complexity.csv','Measured runtime/resources and theoretical complexity'],
 ['Consistency audit','canonical_result_consistency_gate.csv; canonical_manuscript_source_map.csv','Hard result-alignment gate and source mapping'],
],columns=['paper_location','source_files','scope'])
save_csv(mapping,'paper_table_source_mapping.csv')
save_csv(pd.DataFrame(SOURCE_SNAPSHOTS),'source_snapshot_hashes.csv')

readme=f"""# SAUIR-Hybrid Unified Reproducibility Run V2\n\nRun ID: {RUN_ID}\n\nThis package is the only authoritative numerical source for the revised manuscript.\nIt contains deterministic nested retained histories, direct semantic-evidence degradation,\nBPR-MF and LightGCN secondary benchmarks, exact paired tests with Holm correction,\neffect sizes, paired bootstrap intervals, runtime logs, and a hard consistency gate.\n\nDo not combine these outputs with results from an earlier run.\nThe manuscript must be updated only from canonical_manuscript_source_map.csv.\n"""
(OUT/'README.md').write_text(readme,encoding='utf-8')

manifest=[]
for p in sorted(OUT.rglob('*')):
    if p.is_file() and p.suffix!='.zip':
        h=hashlib.sha256()
        with open(p,'rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
        manifest.append({'relative_path':str(p.relative_to(OUT)),'bytes':p.stat().st_size,'sha256':h.hexdigest()})
manifest_df=pd.DataFrame(manifest); save_csv(manifest_df,'file_manifest_sha256.csv')

required=['canonical_result_consistency_gate.csv','canonical_manuscript_source_map.csv',
          'semantic_degradation_per_user.csv','modern_baselines_per_user.csv',
          'all_beauty_fixed_candidate_with_modern_paired_tests_holm.csv',
          'all_beauty_complete_pool_with_modern_paired_tests_holm.csv','runtime_resource_log.csv']
for name in required:
    path=OUT/name
    assert path.exists() and path.stat().st_size>0, f'Missing required output: {name}'

zip_path=OUT/f'{RUN_ID}_outputs.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as z:
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p!=zip_path: z.write(p,arcname=str(p.relative_to(OUT)))
with zipfile.ZipFile(zip_path) as z:
    assert len(z.infolist())>0 and z.testzip() is None
print('COMPLETE. ZIP:',zip_path)
print('ZIP bytes:',zip_path.stat().st_size,'entries:',len(zipfile.ZipFile(zip_path).infolist()))
print('Server artefacts are complete in:', OUT)
