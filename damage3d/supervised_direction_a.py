"""Standalone supervised Direction A; existing H3 modules are not modified."""
from __future__ import annotations
import argparse
import copy
import csv
from dataclasses import replace
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from .classes import DAMAGE_CLASSES
from .detectability import FusionModel
from .experiment_data import regions, provenance, validate_detector, match_rows, read_json, write_json
from .observations import iter_observations, probs_of
from .run_state import sha256_file

METHODS = ('mean','max','llr','pi_mean','pi_llr','censored')
EXTRA = ('best_view', 'annotated_view')      # senza parametri: soglia su C_cal, nessun fit
ALL_METHODS = METHODS + EXTRA
GEOMETRIES = ('effective', 'distance', 'angle', 'constant')
T0 = time.time()

def _rss_gib():
    try:  # Linux: resident set size of this process
        with open('/proc/self/statm') as f:
            return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**30
    except (OSError, ValueError, AttributeError):
        return float('nan')

def _hms(seconds):
    if not np.isfinite(seconds):
        return '?'
    seconds = int(round(seconds))
    return f'{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}'

def log(msg):
    now = time.time()
    stamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))
    print(f'[{stamp} | +{_hms(now - T0)} | RSS {_rss_gib():.1f} GiB] {msg}', flush=True)

def eta(done, total, start):
    """'x%, ETA h:mm:ss (end ~HH:MM:SS)' from the progress since ``start``."""
    dt = time.time() - start
    if done <= 0 or total <= 0:
        return 'ETA ?'
    left = dt * max(total - done, 0) / done
    end = time.strftime('%H:%M:%S', time.localtime(time.time() + left))
    return f'{100 * done / total:.1f}%, ETA {_hms(left)} (end ~{end})'

def log_size(run):
    """Shards, records and GiB of the observation log, from the .npy headers only."""
    files = sorted((Path(run) / 'observations').glob('chunk_*_batch_*.npy'))
    total = sum(len(np.load(f, mmap_mode='r', allow_pickle=False)) for f in files)
    return len(files), total, sum(f.stat().st_size for f in files) / 2**30

def scan(run, src, label, every=25):
    """iter_observations over the sorted ids ``src`` with timestamped progress.
    All views of a point are in one block, so points seen / len(src) is the exact progress."""
    n_files, n_total, gib = log_size(run)
    log(f'{label}: streaming observation log ({n_files} shards, {n_total:,} records, {gib:.1f} GiB) '
        f'for {len(src):,} points...')
    start = time.time(); blocks = records = points = 0
    for obs in iter_observations(run, src):
        blocks += 1; records += len(obs)
        si = obs['source_index']
        points += int(np.count_nonzero(si[1:] != si[:-1]) + 1) if len(si) else 0
        yield obs
        if blocks % every == 0:
            log(f'  {label}: {blocks} blocks, {points:,}/{len(src):,} points, {records:,} records '
                f'({records / max(time.time() - start, 1e-9) / 1e6:.1f} M/s), {eta(points, len(src), start)}')
    log(f'{label}: log done, {blocks} blocks, {points:,}/{len(src):,} points with records, {records:,} records, '
        f'{_hms(time.time() - start)}')

def f1_grid(y, s, w, grid):
    """F1 for every threshold of the grid; same arithmetic as metrics()['f1'] without the AP sort."""
    y = np.asarray(y); w = np.asarray(w, float); pos = y == 1; neg = y == 0
    wp, wn = w[pos], w[neg]; sp, sn = s[pos], s[neg]
    out = []
    for t in grid:
        kp = sp >= t
        tp = float(wp[kp].sum()); fn = float(wp[~kp].sum()); fp = float(wn[sn >= t].sum())
        out.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)
    return out

def sigmoid(x):
    return np.exp(-np.logaddexp(0.,-np.asarray(x,dtype=float)))

def logit(x):
    return np.log(x)-np.log1p(-x)

def aggregate(point,p,g,n,rho,g50,beta,clip):
    p=np.asarray(p,float)
    if np.any(~np.isfinite(p)) or np.any((p<0)|(p>1)):
        raise ValueError('Invalid probability')
    if np.any(~np.isfinite(g)) or np.any(g<=0):
        raise ValueError('Invalid GSD')
    count=np.bincount(point,minlength=n)
    lam=logit(np.clip(p,clip,1-clip))-logit(rho)
    z=(np.log(g50)-np.log(g))/beta
    logpi=-np.logaddexp(0.,-z)
    logone=-np.logaddexp(0.,z)
    pi=np.exp(logpi)
    b=lambda x: np.bincount(point,weights=x,minlength=n)
    mx=np.full(n,-np.inf); np.maximum.at(mx,point,p)
    den=b(pi)
    return dict(count=count,pi_sum=den,mean=b(p)/np.maximum(count,1),max=mx,
                llr=b(lam),pi_mean=b(pi*p)/np.maximum(den,np.finfo(float).tiny),
                pi_llr=b(pi*lam),censored=b(np.logaddexp(logpi+lam,logone)))

def tempering_factor(n,alpha,mode='global'):
    """global: alpha. design_effect: Kish design effect of n equicorrelated views with correlation r=alpha,
    1/(1+r(n-1)), so the discount follows the number of views of each point (n = views for llr, sum of pi
    = expected resolved views for pi_llr/censored) and relaxes automatically when views are removed."""
    if mode=='global': return alpha
    return 1./(1.+alpha*np.maximum(np.asarray(n,float)-1.,0.))

def views_of(a,method):
    return a['count'] if method=='llr' else a['pi_sum']

def probability(a,method,alpha,base,mode='global',offset=None):
    """offset: posterior log-odds intercept (default logit(base) = logit rho of the detector calibration)."""
    if method in ('mean','max','pi_mean'): return a[method]
    b=logit(base) if offset is None else offset
    return sigmoid(b+tempering_factor(views_of(a,method),alpha,mode)*a[method])

def fit_intercept(z,y,w,b0,iters=25,safeguard=False):
    """Weighted logistic intercept b for s = sigmoid(b + z) (Newton; concave in b). Area/inclusion weights
    of the C_fit sample make it the bridge-level prior instead of the DACL10K prevalence rho."""
    b=float(b0); y=np.asarray(y,float); w=np.asarray(w,float)
    if not safeguard:  # Preserve the original v2 numerical path for its frozen protocol.
        for _ in range(iters):
            s=sigmoid(b+z); g=float(np.sum(w*(s-y))); h=float(np.sum(w*s*(1-s)))
            if h<=0: break
            step=g/h; b-=step
            if abs(step)<1e-9: break
        return b
    # Bracketed Newton: the exact root lies between logit(weighted prevalence)
    # minus the maximum and minimum evidence. Never accept a divergent step.
    center=logit(np.average(y,weights=w))
    lo,hi=center-np.max(z),center-np.min(z)
    b=float(np.clip(b,lo,hi))
    for _ in range(max(iters,64)):
        s=sigmoid(b+z); g=float(np.sum(w*(s-y))); h=float(np.sum(w*s*(1-s)))
        if abs(g)<=1e-12*np.sum(w): break
        if g>0: hi=b
        else: lo=b
        trial=b-g/h if h>0 else np.nan
        b=float(trial if lo<trial<hi else (hi+lo)/2)
    else: raise ArithmeticError("Intercept did not converge")
    return b

def nll(y,s,w):
    s=np.clip(s,1e-7,1-1e-7)
    return float(np.average(-y*np.log(s)-(1-y)*np.log1p(-s),weights=w))

def metrics(y,s,w,t):
    y=np.asarray(y); w=np.asarray(w,float); pred=s>=t
    tp=float(w[(y==1)&pred].sum()); fp=float(w[(y==0)&pred].sum())
    fn=float(w[(y==1)&~pred].sum())
    order=np.argsort(-s,kind='stable'); ss=s[order]; yy=y[order]; ww=w[order]
    ends=np.r_[np.flatnonzero(np.diff(ss)!=0),len(ss)-1]
    pos=float(w[y==1].sum()); neg=float(w[y==0].sum())
    ct=np.cumsum(ww*yy)[ends]; cw=np.cumsum(ww)[ends]
    ap=float(np.sum(np.diff(np.r_[0.,ct/pos])*(ct/cw))) if pos>0 else None
    return dict(n=len(y),positive=int((y==1).sum()),negative=int((y==0).sum()),
        positive_weight=pos,negative_weight=neg,nll=nll(y,s,w),
        brier=float(np.average((s-y)**2,weights=w)),ap=ap,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        iou=tp/(tp+fp+fn) if tp+fp+fn else None,threshold=float(t))

def cfgload(path):
    q=read_json(path)
    active=q['classes']
    if not active or len(set(active))!=len(active) or set(active)-set(DAMAGE_CLASSES):
        raise ValueError('Declare unique known active classes')
    for key in ('min_views','min_regions','sample_per_region','max_cached_observations'):
        if not isinstance(q[key],int) or q[key]<1: raise ValueError(key)
    if not q['g50_grid'] or not q['beta_grid'] or not q['alpha_grid'] or not q['threshold_grid']:
        raise ValueError('Empty grid')
    for key in ('g50_grid','beta_grid'):
        if any(not np.isfinite(x) or x<=0 for x in q[key]): raise ValueError(key)
    if any(not 0<x<=1 for x in q['alpha_grid']): raise ValueError('alpha_grid')
    if any(not 0<x<1 for x in q['threshold_grid']): raise ValueError('threshold_grid')
    if q.get('geometry', 'effective') not in GEOMETRIES:
        raise ValueError('geometry must be effective, distance or angle')
    if q.get('tempering','global') not in ('global','design_effect'):
        raise ValueError('tempering must be global or design_effect (alpha_grid = inter-view correlation r)')
    if not isinstance(q.get('fit_offset',False),bool): raise ValueError('fit_offset must be true/false')
    floors=q.get('fit_min_view_gsd',[])
    if not isinstance(floors,list) or any(not np.isfinite(x) or x<=0 for x in floors) or len(set(floors))!=len(floors):
        raise ValueError('fit_min_view_gsd must be a list of distinct positive GSD floors')
    return q

def pick_min(point, key):
    """Per ogni punto presente: (punto, indice del record con key minima). Pareggio: primo in ordine camera."""
    order = np.lexsort((key, point)); ps = point[order]
    first = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]
    return ps[first], order[first]

def view_g(model, obs, geometry='effective', ref=None):
    """GSD usato dalla fusione. effective = distanza+angolo; distance = cos ignorato;
    angle = GSD frontale congelato a `ref` (mediana da preflight), varia solo l'angolo."""
    if geometry == 'effective':
        return model.view_gsd(obs['gsd_frontal'], obs['cos_theta'], obs['map_scale'])
    if geometry == 'constant':
        if ref is None or not np.isfinite(ref) or ref<=0:
            raise ValueError('Constant geometry needs the development reference GSD')
        return np.full(len(obs),ref,dtype=float)
    if geometry == 'distance':
        return replace(model, gsd='frontal').view_gsd(obs['gsd_frontal'], None, obs['map_scale'])
    if geometry == 'angle':
        if ref is None or not np.isfinite(ref) or ref <= 0:
            raise ValueError('geometry=angle needs reference_gsd from preflight')
        return replace(model, gsd='effective').view_gsd(np.full(len(obs), ref), obs['cos_theta'], 1.0)
    raise ValueError(geometry)

def annotated_pairs(a, d):
    """(N,2) id camera delle due viste annotate del blocco di ogni punto (ordine di d)."""
    meta = read_json(Path(a.run) / 'observations/meta.json')
    cam_of = {c['stem']: int(c['camera']) for c in meta['cameras']}
    with np.load(a.regions, allow_pickle=False) as f:
        if 'block' not in f.files:
            raise ValueError('regions NPZ senza colonna block (serve l\'output di lift_gt)')
        block = f['block'][np.argsort(f['source_index'])].astype(int)
    with open(a.splits, newline='', encoding='utf-8-sig') as f:
        table = {int(r['block_id']): r for r in csv.DictReader(f)}
    pair = np.full((len(block), 2), -1, np.int64)
    for b in np.unique(block):
        if b not in table:
            raise ValueError(f'Blocco {b} assente da splits.csv')
        for j, key in enumerate(('view1', 'view2')):
            stem = table[b][key].strip()
            if stem not in cam_of:
                raise ValueError(f'Vista annotata {stem} non presente nelle camere del run')
            pair[block == b, j] = cam_of[stem]
    return pair

def context(a):
    q=cfgload(a.config)
    log(f"config {a.config}: classes {q['classes']}, min_views {q['min_views']}, min_regions {q['min_regions']}, "
        f"grids g50 {len(q['g50_grid'])} x beta {len(q['beta_grid'])} x alpha {len(q['alpha_grid'])}, "
        f"{len(q['threshold_grid'])} thresholds; tempering {q.get('tempering','global')}, "
        f"fit_offset {q.get('fit_offset',False)}, fit_min_view_gsd {q.get('fit_min_view_gsd',[])}")
    d=regions(a.regions,a.buffer,log=lambda m: log('  '+m)); p=read_json(a.params)
    log(f"regions: {len(d['source_index']):,} points, "+', '.join(f"{s} {int((d['split']==s).sum()):,}" for s in ('C_fit','C_cal','T')))
    validate_detector(a.run,p)
    model=FusionModel.from_dict('llr',p)
    if any(abs(p['classes'][c].get('base_rate',p['classes'][c]['rho'])-p['classes'][c]['rho'])>1e-12 for c in q['classes']):
        raise ValueError('This protocol fixes posterior offset to rho too')
    log('params: detector calibration and rho match the run')
    prov=provenance(a.run,a.regions,a.config,log=lambda m: log('  '+m))
    log('provenance: run complete, observation inventory verified')
    if getattr(a,'cv_plan',None) is not None:
        plan=read_json(a.cv_plan)
        if (prov!=plan['provenance'] or sha256_file(a.params)!=plan['params_sha256']
                or a.buffer!=plan['buffer'] or sha256_file(a.splits)!=plan['splits_sha256']
                or sha256_file(Path(__file__))!=plan['implementation_sha256']):
            raise ValueError('Cross-fit plan/input mismatch')
        groups,inv=np.unique(d['region'],return_inverse=True)
        bins=plan['group_bin']
        if set(groups)!=set(bins): raise ValueError('Unexpected groups')
        role=np.array(['T' if bins[g]==a.fold else 'C_cal' if bins[g]==(a.fold+1)%4 else 'C_fit' for g in groups])
        d['split']=role[inv.ravel()]
        q=dict(q,geometry=a.variant)
        prov=dict(prov,plan_sha256=sha256_file(a.cv_plan),fold=a.fold,variant=a.variant)
        log(f'cross-fit {a.fold}/{a.variant}: '+', '.join(f'{r}={list(groups[role==r])}' for r in ('C_fit','C_cal','T')))
    return q,d,p,model,prov

def report_support(d,rows,counts,q):
    report={}
    for split in ('C_fit','C_cal'):
        report[split]={}
        for c in q['classes']:
            j=list(DAMAGE_CLASSES).index(c); use=d['split'][rows]==split
            per={}
            for r in np.unique(d['region'][rows][use]):
                mask=use&(d['region'][rows]==r); y=d['labels'][rows,j]; ok=mask&(counts[:,j]>=q['min_views'])
                per[str(r)]={
                    'known_positive':int((mask&(y==1)).sum()),'known_negative':int((mask&(y==0)).sum()),
                    'unknown':int((mask&(y<0)).sum()),'usable_positive':int((ok&(y==1)).sum()),
                    'usable_negative':int((ok&(y==0)).sum()),
                    'positive_area':float(d['area'][rows][ok&(y==1)].sum()),
                    'negative_area':float(d['area'][rows][ok&(y==0)].sum())}
            report[split][c]=per
    return report

def preflight(a):
    q,d,p,model,prov=context(a)
    rows=np.flatnonzero(np.isin(d['split'],['C_fit','C_cal']))
    if not len(rows): raise ValueError('No development points')
    counts=np.zeros((len(d['source_index']),len(DAMAGE_CLASSES)),np.uint32)
    n_rec=np.zeros(len(d['source_index']),np.int64)
    gmin=float('inf'); gmax=0.
    frontal=np.empty(log_size(a.run)[1],np.float32); used=0     # upper bound, no list + concatenate copy
    for obs in scan(a.run,d['source_index'][rows],'preflight C_fit+C_cal'):
        g=model.view_gsd(obs['gsd_frontal'],obs['cos_theta'],obs['map_scale'])
        gmin=min(gmin,float(g.min())); gmax=max(gmax,float(g.max()))
        frontal[used:used+len(obs)]=(np.asarray(obs['gsd_frontal'],np.float64)*np.asarray(obs['map_scale'],np.float64)).astype(np.float32)
        used+=len(obs)
        ix=match_rows(obs['source_index'],d); pp=probs_of(obs)
        if np.any(np.isinf(pp)) or np.any(np.isfinite(pp)&((pp<0)|(pp>1))): raise ValueError('Invalid p')
        lo=int(ix.min()); span=int(ix.max())-lo+1                 # one point range per block: bincount on it
        n_rec[lo:lo+span]+=np.bincount(ix-lo,minlength=span)
        for j in range(len(DAMAGE_CLASSES)):
            counts[lo:lo+span,j]+=np.bincount(ix[np.isfinite(pp[:,j])]-lo,minlength=span).astype(np.uint32)
    if not used: raise ValueError('No observations for development points')
    log(f'preflight: median frontal GSD over {used:,} records...')
    reference=float(np.median(frontal[:used],overwrite_input=True)); del frontal
    log(f'preflight: GSD effective range [{gmin:.4g}, {gmax:.4g}], reference frontal GSD {reference:.4g}')
    report=report_support(d,rows,counts[rows],q); failures=[]
    for split in report:
        for c,rr in report[split].items():
            if sum(x['usable_positive'] for x in rr.values())==0: failures.append(f'{split}/{c}: no usable positives')
            if sum(x['usable_negative'] for x in rr.values())==0: failures.append(f'{split}/{c}: no usable negatives')
            nr=sum(x['usable_positive']+x['usable_negative']>0 for x in rr.values())
            if nr<q['min_regions']: failures.append(f'{split}/{c}: too few supported regions')
            log(f"preflight {split}/{c}: usable positive {sum(x['usable_positive'] for x in rr.values()):,} in "
                f"{sum(x['usable_positive']>0 for x in rr.values())} regions, usable negative "
                f"{sum(x['usable_negative'] for x in rr.values()):,}, supported regions {nr}")
    fit_rows,_=select_fit(d,q); fit_records=int(n_rec[fit_rows].sum())
    log(f"preflight: fit sample {len(fit_rows):,} C_fit points -> {fit_records:,} records "
        f"(max_cached_observations {q['max_cached_observations']:,})")
    if fit_records>q['max_cached_observations']:
        failures.append(f"fit cache: {fit_records:,} records > max_cached_observations {q['max_cached_observations']:,}")
    for f in failures: log('preflight FAILURE: '+f)
    write_json(a.out,dict(protocol='supervised_a_v1',provenance=prov,config=q,
        support=report,failures=failures,passed=not failures,gsd_range=[gmin,gmax],
        fit_cache_estimate=dict(points=int(len(fit_rows)),records=fit_records),
        geometry=q.get('geometry','effective'),reference_gsd=reference,
        limitations=['No automatic visual GT audit','No local area-weight validation','T labels not summarized']))
    if failures: raise SystemExit('Preflight failed; inspect the saved JSON')

def select_fit(d, q):
    """Campione stratificato di C_fit: regione x pattern di label su TUTTE le classi attive."""
    rng = np.random.default_rng(q["seed"])
    sampling = q.get("sampling", {})
    limits = (sampling.get("positive_per_region"),          # None = tutti i positivi
              sampling.get("negative_per_region", 2000),
              sampling.get("unknown_per_region", 1000))
    for v in limits:
        if v is not None and (not isinstance(v, int) or v < 1):
            raise ValueError("Le quote devono essere interi positivi (positive_per_region puo' essere null).")
    cols = [list(DAMAGE_CLASSES).index(c) for c in q["classes"]]
    lab = d["labels"][:, cols]
    stratum = np.where((lab == 1).any(axis=1), 0, np.where((lab == 0).any(axis=1), 1, 2))
    train = d["split"] == "C_fit"
    selected, weights = [], []
    for region in np.unique(d["region"][train]):
        in_region = train & (d["region"] == region)
        groups = []
        for s, limit in enumerate(limits):
            candidates = np.flatnonzero(in_region & (stratum == s))
            if s == 0 and limit is not None and len(candidates):
                # Capped positives: one sub-stratum per primary class = rarest class (in this region)
                # among those the point is positive for, so a dominant class (surface) cannot
                # crowd out rare ones (crack). Disjoint sub-strata keep weights = n/k exact.
                pos = lab[candidates] == 1
                rank = np.argsort(np.argsort(pos.sum(axis=0), kind="stable"), kind="stable")
                primary = np.argmin(np.where(pos, rank, len(cols)), axis=1)
                groups += [(candidates[primary == k], limit) for k in np.unique(primary)]
            else:
                groups.append((candidates, limit))
        for candidates, limit in groups:
            if len(candidates) == 0:
                continue
            if limit is None or len(candidates) <= limit:
                picked = candidates
            else:
                picked = np.sort(rng.choice(candidates, size=limit, replace=False))
            selected.extend(picked.tolist())
            weights.extend((d["area"][picked] / (len(picked) / len(candidates))).tolist())
    if not selected:
        raise ValueError("Nessun punto selezionato in C_fit.")
    selected = np.asarray(selected, dtype=np.int64); weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(selected)
    return selected[order], weights[order]

def cache_fit(a,d,rows,model,q,geometry='effective',ref=None):
    chunks=[]; total=0
    for obs in scan(a.run,d['source_index'][rows],'fit cache'):
        total+=len(obs)
        if total>q['max_cached_observations']:
            raise ValueError('Observation cache cap exceeded: reduce sample_per_region in a new config')
        chunks.append(obs)
    if not chunks: raise ValueError('No fit observations')
    obs=np.concatenate(chunks); order=np.lexsort((obs['camera'],obs['source_index'])); obs=obs[order]
    if np.any((obs['source_index'][1:]==obs['source_index'][:-1])&(obs['camera'][1:]==obs['camera'][:-1])):
        raise ValueError('Duplicate point-camera across chunks')
    ix=np.searchsorted(d['source_index'][rows],obs['source_index'])
    # effective GSD (same definition as freeze --min-view-gsd), used only by the view-dropout replicas
    geff=replace(model,gsd='effective').view_gsd(obs['gsd_frontal'],obs['cos_theta'],obs['map_scale'])
    return ix,probs_of(obs),view_g(model,obs,geometry,ref),geff

def fit(a):
    q,d,p,model,prov=context(a); pre=read_json(a.preflight)
    if not pre['passed'] or pre['provenance']!=prov or pre['config']!=q: raise ValueError('Preflight mismatch')
    geometry=q.get('geometry','effective'); ref=pre.get('reference_gsd')
    rows,w=select_fit(d,q)
    log(f"fit: {len(rows):,} sampled C_fit points in {len(np.unique(d['region'][rows]))} regions, geometry {geometry}")
    ix,pp,g,ge=cache_fit(a,d,rows,model,q,geometry,ref); result={}
    log(f'fit: cached {len(ix):,} observations')
    mode=q.get('tempering','global'); floors=q.get('fit_min_view_gsd',[]); n0=len(rows)
    labels=d['labels'][rows]; region=d['region'][rows]
    if floors:
        # view-dropout replicas: each sampled point is repeated with only the views of effective GSD >= floor,
        # so the coarse-view regime (tail of pi, tempering with few views) enters the likelihood.
        # Weights are split evenly across the 1+K copies: total weight per point unchanged.
        parts=[(ix,pp,g)]
        for k,fl in enumerate(floors,1):
            m_=ge>=fl; parts.append((ix[m_]+k*n0,pp[m_],g[m_]))
            log(f'fit: replica {k} min_view_gsd {fl:g}: {int(m_.sum()):,}/{len(ge):,} observations, '
                f'{len(np.unique(ix[m_])):,}/{n0:,} points with >=1 view')
        ix=np.concatenate([x[0] for x in parts]); pp=np.concatenate([x[1] for x in parts]); g=np.concatenate([x[2] for x in parts])
        K=len(floors)+1; w=np.tile(w,K)/K; labels=np.tile(labels,(K,1)); region=np.tile(region,K)
    N=len(w)
    n_grid=len(q['g50_grid'])*len(q['beta_grid']); t_fit=time.time(); done=0
    for c in q['classes']:
        j=list(DAMAGE_CLASSES).index(c); valid=np.isfinite(pp[:,j]); ids=ix[valid]; pc=pp[valid,j]; gc=g[valid]
        y=labels[:,j]; count=np.bincount(ids,minlength=N); use=(y>=0)&(count>=q['min_views'])
        if len(np.unique(y[use]))!=2 or len(np.unique(region[use]))<q['min_regions']:
            raise ValueError(f'{c}: sampled support insufficient; increase sample_per_region')
        rho=float(model.rho[j]); best={}; curve=[]
        log(f"fit {c}: {int((y[use]==1).sum()):,} positive / {int((y[use]==0).sum()):,} negative usable sampled points, "
            f"{len(pc):,} observations, {n_grid} (g50, beta) pairs")
        for g50 in q['g50_grid']:
            for beta in q['beta_grid']:
                agg=aggregate(ids,pc,gc,N,rho,g50,beta,model.p_clip); done+=1
                for method in METHODS:
                    alphas=[1.] if method in ('mean','max','pi_mean') else q['alpha_grid']
                    for alpha in alphas:
                        offset=None
                        if method not in ('mean','max','pi_mean') and q.get('fit_offset',False):
                            z=tempering_factor(views_of(agg,method)[use],alpha,mode)*agg[method][use]
                            offset=fit_intercept(z,y[use],w[use],logit(rho),safeguard='plan_sha256' in prov)
                        s=probability(agg,method,alpha,rho,mode,offset)
                        loss=nll(y[use],s[use],w[use])
                        record=dict(nll=loss,g50=g50,beta=beta,alpha=alpha)
                        if offset is not None: record['offset']=offset
                        if method not in best or loss<best[method]['nll']-1e-12: best[method]=record
                        if method=='censored': curve.append(record)
        bc=best['censored']
        if geometry=='constant':
            bc['pi_constant']=float(sigmoid((np.log(bc['g50'])-np.log(ref))/bc['beta']))
        log(f"fit {c}: grid done, censored best nll {bc['nll']:.5f} (g50 {bc['g50']}, beta {bc['beta']}, "
            f"{'alpha' if mode=='global' else 'r'} {bc['alpha']}"
            +(f", prior {sigmoid(bc['offset']):.4f} vs rho {rho:.4f}" if 'offset' in bc else '')
            +f"); {eta(done, n_grid*len(q['classes']), t_fit)}")
        for method, record in best.items():
            keys=('g50','beta') if method=='pi_mean' else ('g50','beta','alpha') if method in ('pi_llr','censored') else ('alpha',) if method=='llr' else ()
            record['boundary_parameters']=[key for key in keys if record[key] in (min(q[key+'_grid']),max(q[key+'_grid']))]
        edge={m_:r_['boundary_parameters'] for m_,r_ in best.items() if r_['boundary_parameters']}
        if edge: log(f"fit {c}: optimum on grid boundary: "+', '.join(f"{m_} {'/'.join(v)}" for m_,v in edge.items()))
        
        region_support = {}
        
        for reg in np.unique(region):
            region_mask = region == reg

            region_support[str(reg)] = {
                "positive_sampled": int(
                    np.sum(region_mask & (y == 1))
                ),
                "positive_usable": int(
                    np.sum(region_mask & use & (y == 1))
                ),
                "negative_usable": int(
                    np.sum(region_mask & use & (y == 0))
                ),
            }

        profiles = {}

        for parameter in ("g50", "beta", "alpha"):
            profiles[parameter] = []

            for value in q[parameter + "_grid"]:
                profile_nll = min(
                    trial["nll"]
                    for trial in curve
                    if trial[parameter] == value
                )

                profiles[parameter].append({
                    "value": value,
                    "nll": profile_nll,
                    "delta_from_best": (
                        profile_nll - best["censored"]["nll"]
                    ),
                })

        sensitivity = None
        reference_grid = q.get("sensitivity_reference_grid")

        if reference_grid is not None:
            reference_trials = [
                trial
                for trial in curve
                if all(
                    trial[parameter]
                    in reference_grid[parameter + "_grid"]
                    for parameter in ("g50", "beta", "alpha")
                )
            ]

            if not reference_trials:
                raise ValueError(
                    "La griglia di riferimento non è contenuta "
                    "nella ricerca eseguita."
                )

            reference_best = min(
                reference_trials,
                key=lambda trial: trial["nll"],
            )

            sensitivity = {
                "reference_best": reference_best,
                "expanded_best": best["censored"],
                "nll_improvement": (
                    reference_best["nll"]
                    - best["censored"]["nll"]
                ),
            }
        
        result[c]=dict(
                rho=rho,
                methods=best,
                search=curve,
                sample_positive=int((y[use]==1).sum()),
                sample_negative=int((y[use]==0).sum()),
                region_support=region_support,
                positive_regions=np.unique(
                    region[use & (y == 1)]
                ).tolist(),
                profiles=profiles,
                sensitivity=sensitivity,
                supported_regions=np.unique(region[use]).tolist(),
                warnings=['Check boundary optima and flat losses; parameters are not physical measurements'])
    write_json(a.out,dict(protocol='supervised_a_v1',
                            kind='fit',
                            provenance=prov,
                            config=q,
                            base_params=p,
                            results=result,
                            fit_source_index=d['source_index'][rows].tolist(),
                            geometry=dict(mode=geometry,reference_gsd=ref),
                            tempering=mode,fit_offset=q.get('fit_offset',False),fit_min_view_gsd=floors,
                            fit_weighting="region x label-pattern over all active classes (positive/negative/unknown strata); area / inclusion probability",
                            ))

def check_artifact(artifact,prov,q,p):
    if artifact['protocol']!='supervised_a_v1' or artifact['provenance']!=prov or artifact['config']!=q or artifact['base_params']!=p:
        raise ValueError('Artifact/config/base parameters/provenance mismatch')

def score_split(a,d,model,q,artifact,split,pair,degradation=None):
    rows=np.flatnonzero(d['split']==split)
    if not len(rows): raise ValueError('Empty '+split)
    n=len(rows); src=d['source_index'][rows]; eff=replace(model,gsd='effective')
    sums={c:{m:np.zeros(n) for m in METHODS} for c in q['classes']}
    counts={c:np.zeros(n,np.int64) for c in q['classes']}
    pisum={c:{m:np.zeros(n) for m in ('pi_llr','censored')} for c in q['classes']}
    extra={c:{m:np.full(n,np.nan) for m in EXTRA} for c in q['classes']}
    geo=dict(g_eff_min=np.full(n,np.nan),g_front_min=np.full(n,np.nan),cos_max=np.full(n,np.nan),n_views=np.zeros(n,np.int64),
             g_eff_gmean=np.full(n,np.nan))
    over={c:np.zeros(n,np.int64) for c in q['classes']}       # views with g > g50 of the censored fit
    g50c={c:artifact['results'][c]['methods']['censored']['g50'] for c in q['classes']}
    gm=artifact.get('geometry',{'mode':'effective','reference_gsd':None})
    dmin=(degradation or {}).get('min_view_gsd')
    kept=seen=0
    for obs in scan(a.run,src,'score '+split):
        seen+=len(obs)
        if dmin is not None:                                   # stress test: drop views finer than dmin
            obs=obs[eff.view_gsd(obs['gsd_frontal'],obs['cos_theta'],obs['map_scale'])>=dmin]
            if not len(obs): continue
        kept+=len(obs)
        g=view_g(model,obs,gm['mode'],gm['reference_gsd']); pp=probs_of(obs)
        ids=np.searchsorted(src,obs['source_index']); unique,inv=np.unique(ids,return_inverse=True)
        geff=eff.view_gsd(obs['gsd_frontal'],obs['cos_theta'],obs['map_scale'])
        starts=np.r_[0,np.flatnonzero(np.diff(inv))+1]          # obs ordinate per (punto, camera)
        geo['g_eff_min'][unique]=np.minimum.reduceat(geff,starts)
        geo['g_eff_gmean'][unique]=np.exp(np.add.reduceat(np.log(geff),starts)/np.diff(np.r_[starts,len(inv)]))
        geo['g_front_min'][unique]=np.minimum.reduceat(np.asarray(obs['gsd_frontal'],float)*np.asarray(obs['map_scale'],float),starts)
        geo['cos_max'][unique]=np.maximum.reduceat(np.abs(obs['cos_theta'].astype(float)),starts)
        geo['n_views'][unique]=np.diff(np.r_[starts,len(inv)])
        annotated=(obs['camera'][:,None]==pair[rows[ids]]).any(axis=1)
        for c in q['classes']:
            j=list(DAMAGE_CLASSES).index(c); valid=np.isfinite(pp[:,j]); local=inv[valid]
            rho=artifact['results'][c]['rho']; raw=pp[valid,j]; gg=g[valid]
            over[c][unique]+=np.bincount(local[gg>g50c[c]],minlength=len(unique))
            first=True; cache={}
            for method in METHODS:
                r=artifact['results'][c]['methods'][method]
                # mean/max/llr do not use g50/beta; each pi-method uses only its own (g50, beta)
                key=None if method in ('mean','max','llr') else (r['g50'],r['beta'])
                if key not in cache:
                    cache[key]=aggregate(local,raw,gg,len(unique),rho,r['g50'],r['beta'],model.p_clip)
                agg=cache[key]
                if first:
                    counts[c][unique]+=agg['count']; first=False
                if method in pisum[c]: pisum[c][method][unique]+=agg['pi_sum']
                if method=='max':
                    sums[c][method][unique]=np.maximum(sums[c][method][unique],agg['max'])
                elif method=='mean': sums[c][method][unique]+=agg['mean']*agg['count']
                elif method=='pi_mean':
                    sums[c][method][unique]=agg[method]
                else: sums[c][method][unique]+=agg[method]
            ge=geff[valid]; pts,k=pick_min(local,ge)             # best_view: vista con g effettivo minimo
            extra[c]['best_view'][unique[pts]]=raw[k]
            am=annotated[valid]
            if am.any():                                          # annotated_view: riferimento circolare (stessa immagine del GT)
                pts,k=pick_min(local[am],ge[am]); extra[c]['annotated_view'][unique[pts]]=raw[am][k]
    scores={}
    for c in q['classes']:
        scores[c]={}
        for m in METHODS:
            x=sums[c][m]
            if m=='mean': x=x/np.maximum(counts[c],1)
            elif m not in ('max','pi_mean'):
                r=artifact['results'][c]['methods'][m]; nv=counts[c] if m=='llr' else pisum[c][m]
                b=r.get('offset',logit(artifact['results'][c]['rho']))
                x=sigmoid(b+tempering_factor(nv,r['alpha'],artifact.get('tempering','global'))*x)
            scores[c][m]=x
        scores[c].update(extra[c])
        with np.errstate(invalid='ignore',divide='ignore'):
            geo[f'{c}__censored_share']=np.where(counts[c]>0,over[c]/np.maximum(counts[c],1),np.nan)
    if dmin is not None:
        log(f"score {split}: degradation min_view_gsd {dmin:g}, kept {kept:,}/{seen:,} records ({kept/max(seen,1):.1%}), "
            f"{int((geo['n_views']>0).sum()):,}/{n:,} points with >=1 view")
    return rows,counts,scores,geo

def freeze(a):
    q,d,p,model,prov=context(a); artifact=read_json(a.fit); check_artifact(artifact,prov,q,p)
    pair=annotated_pairs(a,d)
    degradation=None if a.min_view_gsd is None else dict(min_view_gsd=float(a.min_view_gsd),
        note='views with effective GSD < min_view_gsd dropped in C_cal (thresholds) and T (evaluate); fit unchanged')
    rows,counts,scores,geo=score_split(a,d,model,q,artifact,'C_cal',pair,degradation); thresholds={}; support={}
    log(f"freeze: thresholds on C_cal by F1 over {len(q['threshold_grid'])} values")
    w=d['area'][rows]
    for c in q['classes']:
        j=list(DAMAGE_CLASSES).index(c); y=d['labels'][rows,j]; use=(y>=0)&(counts[c]>=q['min_views'])
        if len(np.unique(y[use]))!=2 or len(np.unique(d['region'][rows][use]))<q['min_regions']: raise ValueError(c+': C_cal support')
        thresholds[c]={}; support[c]=dict(n=int(use.sum()))
        for m in ALL_METHODS:
            ok=use&np.isfinite(scores[c][m])
            if len(np.unique(y[ok]))!=2:
                if m not in EXTRA: raise ValueError(f'{c}/{m}: C_cal support after masking')
                # parameter-free reference with no two-class C_cal support (e.g. annotated views all dropped
                # by --min-view-gsd): no threshold, reported as not evaluable in T; fused methods still fail closed
                thresholds[c][m]=None; support[c][m]=int(ok.sum())
                log(f"freeze {c}/{m}: C_cal support after masking {int(ok.sum()):,} points, "
                    f"{int((y[ok]==1).sum()):,} positive -> reference not evaluable")
                continue
            values=f1_grid(y[ok],scores[c][m][ok],w[ok],q['threshold_grid'])
            thresholds[c][m]=q['threshold_grid'][int(np.argmax(values))]
            support[c][m]=int(ok.sum())
        log(f"freeze {c}: {support[c]['n']:,} usable C_cal points; thresholds "+', '.join(f'{m} {thresholds[c][m]:g}' if thresholds[c][m] is not None else f'{m} -' for m in ALL_METHODS))
    ge=geo['g_eff_min'][np.isfinite(geo['g_eff_min'])]; gf=geo['g_front_min'][np.isfinite(geo['g_front_min'])]
    gg=geo['g_eff_gmean'][np.isfinite(geo['g_eff_gmean'])]
    share={}
    for c in q['classes']:
        x=geo[f'{c}__censored_share'][np.isfinite(geo[f'{c}__censored_share'])]
        share[c]=np.unique(np.quantile(x,[.2,.4,.6,.8])).tolist()   # ties (e.g. many 0 or 1) merge bins
    strata=dict(g_eff_edges=np.quantile(ge,[.2,.4,.6,.8]).tolist(),g_front_edges=np.quantile(gf,[1/3,2/3]).tolist(),
                incidence_edges=[15,30,45,60],g_eff_gmean_edges=np.quantile(gg,[.2,.4,.6,.8]).tolist(),
                censored_share_edges=share,
                source='C_cal geometry only, no labels; open-ended outer bins. g_eff_gmean = geometric mean of the '
                       'effective GSD over the views of a point; censored_share = fraction of views with g > g50 of '
                       'the censored fit of the class')
    log('freeze strata: g_eff_min '+', '.join(f'{v:.3g}' for v in strata['g_eff_edges'])+'; g_eff_gmean '
        +', '.join(f'{v:.3g}' for v in strata['g_eff_gmean_edges'])+'; censored_share '
        +'; '.join(f"{c} "+', '.join(f'{v:.2f}' for v in e) for c,e in share.items()))
    result=copy.deepcopy(artifact); result.update(kind='frozen',fit_sha256=sha256_file(a.fit),thresholds=thresholds,
        threshold_split='C_cal',threshold_support=support,tie_policy='first threshold in config order',
        splits_sha256=sha256_file(a.splits),strata=strata,degradation=degradation)
    write_json(a.out,result)

def evaluate(a):
    q,d,p,model,prov=context(a); artifact=read_json(a.frozen); check_artifact(artifact,prov,q,p)
    if artifact['kind']!='frozen': raise ValueError('Frozen artifact required')
    if artifact['splits_sha256']!=sha256_file(a.splits): raise ValueError('splits.csv diverso da quello del freeze')
    npz=a.out.with_suffix('.npz')
    if npz.exists(): raise FileExistsError(npz)
    pair=annotated_pairs(a,d)
    degradation=artifact.get('degradation')                   # inherited from freeze: same views dropped in C_cal and T
    rows,counts,scores,geo=score_split(a,d,model,q,artifact,'T',pair,degradation); results={}; dump={}
    area=d['area'][rows]; region=d['region'][rows]
    for c in q['classes']:
        j=list(DAMAGE_CLASSES).index(c); y=d['labels'][rows,j]; use=(y>=0)&(counts[c]>=q['min_views']); known=y>=0
        if not use.any(): raise ValueError(c+': no T support')
        thr=artifact['thresholds'][c]
        zs=None
        if a.dacl_calibration:
            from src.eval.probability_calibration import thresholds_from_json
            zt=dict(zip(DAMAGE_CLASSES,thresholds_from_json(a.dacl_calibration,DAMAGE_CLASSES).tolist()))[c]
            zs={}
            for m in ('mean','max','best_view','annotated_view'):
                k=use&np.isfinite(scores[c][m])
                zs[m]=metrics(y[k],scores[c][m][k],area[k],zt) if k.any() else None
        def sel(mask,m):
            k=mask&np.isfinite(scores[c][m])
            return metrics(y[k],scores[c][m][k],area[k],thr[m]) if k.any() and thr.get(m) is not None else None
        per={}
        for m in ALL_METHODS:
            per[m]=sel(use,m)
            if per[m] is not None:
                per[m]['area_support']=float(area[use&np.isfinite(scores[c][m])].sum()/area[use].sum())
        sub=use&np.isfinite(scores[c]['annotated_view'])
        same={m:sel(sub,m) for m in ALL_METHODS} if sub.any() else None
        reg={str(r):{m:sel(use&(region==r),m) for m in ALL_METHODS} for r in np.unique(region[use])}
        log(f"evaluate {c}: {int(use.sum()):,} supported T points; F1 "+', '.join(
            f"{m} {per[m]['f1']:.3f}" if per[m] is not None and per[m]['f1'] is not None else f'{m} -' for m in ALL_METHODS))
        results[c]=dict(methods=per,same_support_as_annotated_view=same,regions=reg,known_points=int(known.sum()),
            supported_points=int(use.sum()),area_coverage=float(area[use].sum()/area[known].sum()), zero_shot_dacl_thresholds=zs)
        dump[f'{c}__use']=use; dump[f'{c}__y']=y.astype(np.int8)
        dump[f'{c}__censored_share']=geo[f'{c}__censored_share'].astype(np.float32)
        for m in ALL_METHODS: dump[f'{c}__{m}']=scores[c][m].astype(np.float32)
    log(f'evaluate: writing {npz}')
    np.savez_compressed(npz,source_index=d['source_index'][rows],region=region.astype(str),area=area,
        g_eff_min=geo['g_eff_min'],g_front_min=geo['g_front_min'],cos_max=geo['cos_max'],n_views=geo['n_views'],
        g_eff_gmean=geo['g_eff_gmean'],**dump)
    write_json(a.out,dict(protocol='supervised_a_v1',frozen_sha256=sha256_file(a.frozen),provenance=prov,
        split='T',results=results,npz_sha256=sha256_file(npz),splits_sha256=sha256_file(a.splits),degradation=degradation,
        limitations=['No paired bootstrap here: see supervised_diagnostics','No axis/tolerance crack metrics','No cross-bridge test']))

def spatial_units(d,buffer,splits_path,regions_path):
    """Atomic components: neither a sub-buffer neighbour nor a shared GT camera may cross folds."""
    from scipy.spatial import cKDTree
    names,ii=np.unique(d['region'],return_inverse=True); ii=ii.ravel()
    members=np.split(np.argsort(ii,kind='stable'),np.cumsum(np.bincount(ii))[:-1])
    xyz=d['xyz']; lo=np.array([xyz[m].min(0) for m in members],float)
    hi=np.array([xyz[m].max(0) for m in members],float)
    parent=list(range(len(names)))
    def root(k):
        while k!=parent[k]: k=parent[k]
        return k
    def join(i,j): parent[root(j)]=root(i)
    with np.load(regions_path,allow_pickle=False) as f:
        block=f['block'][np.argsort(f['source_index'])]
    with open(splits_path,encoding='utf-8-sig',newline='') as f:
        table={int(row['block_id']):row for row in csv.DictReader(f)}
    cameras={}
    for i,ix in enumerate(members):
        for b in np.unique(block[ix]):
            row=table[int(b)]
            if row['group']!=names[i]: raise ValueError(f'Group mismatch in block {b}')
            for key in ('view1','view2'):
                camera=row[key].strip()
                if not camera: raise ValueError('Missing annotation camera')
                join(i,cameras.setdefault(camera,i))
        tree=None
        for j in range(i):
            if root(i)==root(j): continue
            if np.linalg.norm(np.maximum(0,np.maximum(lo[i]-hi[j],lo[j]-hi[i])))>=buffer: continue
            pts=xyz[members[j]]
            pts=pts[np.all((pts>=lo[i]-buffer)&(pts<=hi[i]+buffer),axis=1)]
            if not len(pts): continue
            if tree is None: tree=cKDTree(xyz[ix])
            if np.any(tree.query(pts,distance_upper_bound=buffer,workers=-1)[0]<buffer): join(i,j)
    roots=np.array([root(i) for i in range(len(names))])
    return names,members,np.unique(roots,return_inverse=True)[1].ravel()

def cv_plan(a):
    q,d,p,model,prov=context(a)
    if set(q['classes'])!=set(DAMAGE_CLASSES) or q.get('geometry','effective')!='effective':
        raise ValueError('This protocol requires all five classes and effective geometry')
    names,members,unit=spatial_units(d,a.buffer,a.splits,a.regions)
    U=int(unit.max())+1
    if U<4: raise ValueError('Fewer than four independent spatial components')
    counts=np.zeros((U,len(DAMAGE_CLASSES),2),int); sizes=np.bincount(unit)
    for u,ix in zip(unit,members):
        y=d['labels'][ix]
        counts[u]+=np.stack([(y==0).sum(0),(y==1).sum(0)],axis=1)
    rng=np.random.default_rng(2027); best=None; best_cost=np.inf
    # Fixed search budget/seed; balance label support only, never inspect predictions.
    for _ in range(16000):
        bins=rng.permutation(np.arange(U)%4)
        ng=np.bincount(bins,weights=sizes,minlength=4)
        if ng.min()<q['min_regions']: continue
        h=np.stack([counts[bins==k].sum(0) for k in range(4)])
        if (h==0).any(): continue
        cost=np.mean((4*h/h.sum(0)-1)**2)+np.mean((4*ng/ng.sum()-1)**2)
        if cost<best_cost: best_cost=cost; best=bins.copy()
    if best is None: raise ValueError('No feasible four-bin assignment found; no model was fitted. Inspect group support and buffer components.')
    gb=dict(zip(names,best[unit].tolist()))
    for k in range(4): log(f'CV bin {k}: '+', '.join(names[best[unit]==k]))
    heldout={}
    for k in range(4):
        ids=d['source_index'][np.isin(d['region'],names[best[unit]==k])]
        heldout[str(k)]=hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()
    write_json(a.out,dict(kind='direction_a_oof_1',group_bin=gb,group_unit=dict(zip(names,unit.tolist())),test_ids_sha256=heldout,
        buffer=a.buffer,provenance=prov,params_sha256=sha256_file(a.params),splits_sha256=sha256_file(a.splits),
        implementation_sha256=sha256_file(Path(__file__)),seed=2027,classes=list(DAMAGE_CLASSES),
        primary='No view removal. Pooled area-weighted OOF NLL, constant minus effective, censored only.',
        inference='Two-sided paired component sign flips; Holm across five classes at 0.05. Conditional on OOF fits.',
        secondary='Pooled area-weighted AP; descriptive F1 with fold-specific C_cal thresholds.'))

def cv_run(a):
    """Resume only hash-matched stages. No overwrites of original study outputs."""
    plan=read_json(a.cv_plan)
    if plan['kind']!='direction_a_oof_1': raise ValueError('Wrong plan')
    for v in ('effective','constant'):
        x=copy.copy(a); x.variant=v; x.min_view_gsd=None; x.dacl_calibration=None
        prefix=a.cv_plan.parent/f'cv_{a.fold}_{v}'
        def path(stage): return Path(f'{prefix}_{stage}.json')
        x.preflight,x.fit,x.frozen=(path(t) for t in ('preflight','fit','frozen'))
        _,d,_,_,prov=context(x); del d
        for stage,fn in [('preflight',preflight),('fit',fit),('frozen',freeze),('eval',evaluate)]:
            x.out=path(stage)
            if x.out.exists():
                obj=read_json(x.out)
                if obj.get('provenance')!=prov or (stage=='preflight' and not obj['passed']):
                    raise ValueError(f'Unusable existing output: {x.out}')
                if stage=='frozen' and obj['fit_sha256']!=sha256_file(x.fit): raise ValueError('Fit hash mismatch')
                if stage=='eval' and (obj['frozen_sha256']!=sha256_file(x.frozen) or obj['npz_sha256']!=sha256_file(x.out.with_suffix('.npz'))):
                    raise ValueError('Evaluation hash mismatch')
                log(f'CV: reusing {x.out.name}'); continue
            log(f'CV fold {a.fold} {v}: starting {stage}'); fn(x)

def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    for name,fun in [('preflight',preflight),('fit',fit),('freeze',freeze),('evaluate',evaluate)]:
        s=sub.add_parser(name); s.set_defaults(fun=fun)
        for key in ('run','regions','params','config','out'): s.add_argument('--'+key,required=True,type=Path)
        s.add_argument('--buffer',required=True,type=float)
        if name=='fit': s.add_argument('--preflight',required=True,type=Path)
        if name=='freeze': s.add_argument('--fit',required=True,type=Path)
        if name=='evaluate': s.add_argument('--frozen',required=True,type=Path)
        if name=='evaluate': s.add_argument('--dacl-calibration',type=Path)
        if name in ('freeze','evaluate'): s.add_argument('--splits',required=True,type=Path)
        if name=='freeze': s.add_argument('--min-view-gsd',type=float,default=None,
            help='stress test: drop views with effective GSD below this value (source units, e.g. 0.002 = 2 mm/px); '
                 'evaluate inherits it from the frozen file')
    for name in ('cv-plan','cv-run'):
        s=sub.add_parser(name)
        for key in ('run','regions','params','config','splits'):
            s.add_argument('--'+key,type=Path,required=True)
        s.add_argument('--buffer',type=float,required=True)
        if name=='cv-plan': s.add_argument('--out',type=Path,required=True); s.set_defaults(fun=cv_plan)
        else:
            s.add_argument('--plan',dest='cv_plan',type=Path,required=True)
            s.add_argument('--fold',type=int,choices=range(4),required=True)
    a=parser.parse_args()
    if a.command=='cv-run': return cv_run(a)
    if a.out.exists(): raise FileExistsError(a.out)
    log(f"supervised_direction_a {a.command}: run {a.run}, out {a.out}")
    a.fun(a)
    log(f"supervised_direction_a {a.command}: done, written {a.out}")

if __name__=='__main__': main()
