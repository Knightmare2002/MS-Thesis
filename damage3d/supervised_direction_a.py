"""Standalone supervised Direction A; existing H3 modules are not modified."""
from __future__ import annotations
import argparse
import copy
import csv
from dataclasses import replace
import hashlib
import json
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
GEOMETRIES = ('effective', 'distance', 'angle')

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
    return dict(count=count,mean=b(p)/np.maximum(count,1),max=mx,
                llr=b(lam),pi_mean=b(pi*p)/np.maximum(den,np.finfo(float).tiny),
                pi_llr=b(pi*lam),censored=b(np.logaddexp(logpi+lam,logone)))

def probability(a,method,alpha,base):
    return a[method] if method in ('mean','max','pi_mean') else sigmoid(logit(base)+alpha*a[method])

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
    q=cfgload(a.config); d=regions(a.regions,a.buffer); p=read_json(a.params)
    validate_detector(a.run,p)
    model=FusionModel.from_dict('llr',p)
    if any(abs(p['classes'][c].get('base_rate',p['classes'][c]['rho'])-p['classes'][c]['rho'])>1e-12 for c in q['classes']):
        raise ValueError('This protocol fixes posterior offset to rho too')
    return q,d,p,model,provenance(a.run,a.regions,a.config)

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
    gmin=float('inf'); gmax=0.; frontal=[]
    for obs in iter_observations(a.run,d['source_index'][rows]):
        g=model.view_gsd(obs['gsd_frontal'],obs['cos_theta'],obs['map_scale'])
        gmin=min(gmin,float(g.min())); gmax=max(gmax,float(g.max()))
        frontal.append((np.asarray(obs['gsd_frontal'],np.float64)*np.asarray(obs['map_scale'],np.float64)).astype(np.float32))
        ix=match_rows(obs['source_index'],d); pp=probs_of(obs)
        if np.any(np.isinf(pp)) or np.any(np.isfinite(pp)&((pp<0)|(pp>1))): raise ValueError('Invalid p')
        for j in range(len(DAMAGE_CLASSES)): np.add.at(counts[:,j],ix,np.isfinite(pp[:,j]))
    if not frontal: raise ValueError('No observations for development points')
    reference=float(np.median(np.concatenate(frontal)))
    report=report_support(d,rows,counts[rows],q); failures=[]
    for split in report:
        for c,rr in report[split].items():
            if sum(x['usable_positive'] for x in rr.values())==0: failures.append(f'{split}/{c}: no usable positives')
            if sum(x['usable_negative'] for x in rr.values())==0: failures.append(f'{split}/{c}: no usable negatives')
            nr=sum(x['usable_positive']+x['usable_negative']>0 for x in rr.values())
            if nr<q['min_regions']: failures.append(f'{split}/{c}: too few supported regions')
    write_json(a.out,dict(protocol='supervised_a_v1',provenance=prov,config=q,
        support=report,failures=failures,passed=not failures,gsd_range=[gmin,gmax],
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
        for s, limit in enumerate(limits):
            candidates = np.flatnonzero(in_region & (stratum == s))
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
    for obs in iter_observations(a.run,d['source_index'][rows]):
        total+=len(obs)
        if total>q['max_cached_observations']:
            raise ValueError('Observation cache cap exceeded: reduce sample_per_region in a new config')
        chunks.append(obs)
    if not chunks: raise ValueError('No fit observations')
    obs=np.concatenate(chunks); order=np.lexsort((obs['camera'],obs['source_index'])); obs=obs[order]
    if np.any((obs['source_index'][1:]==obs['source_index'][:-1])&(obs['camera'][1:]==obs['camera'][:-1])):
        raise ValueError('Duplicate point-camera across chunks')
    ix=np.searchsorted(d['source_index'][rows],obs['source_index'])
    return ix,probs_of(obs),view_g(model,obs,geometry,ref)

def fit(a):
    q,d,p,model,prov=context(a); pre=read_json(a.preflight)
    if not pre['passed'] or pre['provenance']!=prov or pre['config']!=q: raise ValueError('Preflight mismatch')
    geometry=q.get('geometry','effective'); ref=pre.get('reference_gsd')
    rows,w=select_fit(d,q); ix,pp,g=cache_fit(a,d,rows,model,q,geometry,ref); result={}
    for c in q['classes']:
        j=list(DAMAGE_CLASSES).index(c); valid=np.isfinite(pp[:,j]); ids=ix[valid]; pc=pp[valid,j]; gc=g[valid]
        y=d['labels'][rows,j]; count=np.bincount(ids,minlength=len(rows)); use=(y>=0)&(count>=q['min_views'])
        if len(np.unique(y[use]))!=2 or len(np.unique(d['region'][rows][use]))<q['min_regions']:
            raise ValueError(f'{c}: sampled support insufficient; increase sample_per_region')
        rho=float(model.rho[j]); best={}; curve=[]
        for g50 in q['g50_grid']:
            for beta in q['beta_grid']:
                agg=aggregate(ids,pc,gc,len(rows),rho,g50,beta,model.p_clip)
                for method in METHODS:
                    alphas=[1.] if method in ('mean','max','pi_mean') else q['alpha_grid']
                    for alpha in alphas:
                        s=probability(agg,method,alpha,rho)
                        loss=nll(y[use],s[use],w[use])
                        record=dict(nll=loss,g50=g50,beta=beta,alpha=alpha)
                        if method not in best or loss<best[method]['nll']-1e-12: best[method]=record
                        if method=='censored': curve.append(record)
        for method, record in best.items():
            keys=('g50','beta') if method=='pi_mean' else ('g50','beta','alpha') if method in ('pi_llr','censored') else ('alpha',) if method=='llr' else ()
            record['boundary_parameters']=[key for key in keys if record[key] in (min(q[key+'_grid']),max(q[key+'_grid']))]
        
        region_support = {}
        
        for region in np.unique(d["region"][rows]):
            region_mask = d["region"][rows] == region

            region_support[str(region)] = {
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
                    d["region"][rows][use & (y == 1)]
                ).tolist(),
                profiles=profiles,
                sensitivity=sensitivity,
                supported_regions=np.unique(d['region'][rows][use]).tolist(),
                warnings=['Check boundary optima and flat losses; parameters are not physical measurements'])
    write_json(a.out,dict(protocol='supervised_a_v1',
                            kind='fit',
                            provenance=prov,
                            config=q,
                            base_params=p,
                            results=result,
                            fit_source_index=d['source_index'][rows].tolist(),
                            geometry=dict(mode=geometry,reference_gsd=ref),
                            fit_weighting="region x label-pattern over all active classes (positive/negative/unknown strata); area / inclusion probability",
                            ))

def check_artifact(artifact,prov,q,p):
    if artifact['protocol']!='supervised_a_v1' or artifact['provenance']!=prov or artifact['config']!=q or artifact['base_params']!=p:
        raise ValueError('Artifact/config/base parameters/provenance mismatch')

def score_split(a,d,model,q,artifact,split,pair):
    rows=np.flatnonzero(d['split']==split)
    if not len(rows): raise ValueError('Empty '+split)
    n=len(rows); src=d['source_index'][rows]; eff=replace(model,gsd='effective')
    sums={c:{m:np.zeros(n) for m in METHODS} for c in q['classes']}
    counts={c:np.zeros(n,np.int64) for c in q['classes']}
    extra={c:{m:np.full(n,np.nan) for m in EXTRA} for c in q['classes']}
    geo=dict(g_eff_min=np.full(n,np.nan),g_front_min=np.full(n,np.nan),cos_max=np.full(n,np.nan),n_views=np.zeros(n,np.int64))
    gm=artifact.get('geometry',{'mode':'effective','reference_gsd':None})
    for obs in iter_observations(a.run,src):
        g=view_g(model,obs,gm['mode'],gm['reference_gsd']); pp=probs_of(obs)
        ids=np.searchsorted(src,obs['source_index']); unique,inv=np.unique(ids,return_inverse=True)
        geff=eff.view_gsd(obs['gsd_frontal'],obs['cos_theta'],obs['map_scale'])
        starts=np.r_[0,np.flatnonzero(np.diff(inv))+1]          # obs ordinate per (punto, camera)
        geo['g_eff_min'][unique]=np.minimum.reduceat(geff,starts)
        geo['g_front_min'][unique]=np.minimum.reduceat(np.asarray(obs['gsd_frontal'],float)*np.asarray(obs['map_scale'],float),starts)
        geo['cos_max'][unique]=np.maximum.reduceat(np.abs(obs['cos_theta'].astype(float)),starts)
        geo['n_views'][unique]=np.diff(np.r_[starts,len(inv)])
        annotated=(obs['camera'][:,None]==pair[rows[ids]]).any(axis=1)
        for c in q['classes']:
            j=list(DAMAGE_CLASSES).index(c); valid=np.isfinite(pp[:,j]); local=inv[valid]
            rho=artifact['results'][c]['rho']; raw=pp[valid,j]; gg=g[valid]
            first=True
            for method in METHODS:
                r=artifact['results'][c]['methods'][method]
                agg=aggregate(local,raw,gg,len(unique),rho,r['g50'],r['beta'],model.p_clip)
                if first:
                    counts[c][unique]+=agg['count']; first=False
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
                r=artifact['results'][c]['methods'][m]; x=sigmoid(logit(artifact['results'][c]['rho'])+r['alpha']*x)
            scores[c][m]=x
        scores[c].update(extra[c])
    return rows,counts,scores,geo

def freeze(a):
    q,d,p,model,prov=context(a); artifact=read_json(a.fit); check_artifact(artifact,prov,q,p)
    pair=annotated_pairs(a,d)
    rows,counts,scores,geo=score_split(a,d,model,q,artifact,'C_cal',pair); thresholds={}; support={}
    w=d['area'][rows]
    for c in q['classes']:
        j=list(DAMAGE_CLASSES).index(c); y=d['labels'][rows,j]; use=(y>=0)&(counts[c]>=q['min_views'])
        if len(np.unique(y[use]))!=2 or len(np.unique(d['region'][rows][use]))<q['min_regions']: raise ValueError(c+': C_cal support')
        thresholds[c]={}; support[c]=dict(n=int(use.sum()))
        for m in ALL_METHODS:
            ok=use&np.isfinite(scores[c][m])
            if len(np.unique(y[ok]))!=2: raise ValueError(f'{c}/{m}: C_cal support after masking')
            values=[metrics(y[ok],scores[c][m][ok],w[ok],t)['f1'] for t in q['threshold_grid']]
            thresholds[c][m]=q['threshold_grid'][int(np.argmax(values))]
            support[c][m]=int(ok.sum())
    ge=geo['g_eff_min'][np.isfinite(geo['g_eff_min'])]; gf=geo['g_front_min'][np.isfinite(geo['g_front_min'])]
    strata=dict(g_eff_edges=np.quantile(ge,[.2,.4,.6,.8]).tolist(),g_front_edges=np.quantile(gf,[1/3,2/3]).tolist(),
                incidence_edges=[15,30,45,60],source='C_cal geometry only, no labels; open-ended outer bins')
    result=copy.deepcopy(artifact); result.update(kind='frozen',fit_sha256=sha256_file(a.fit),thresholds=thresholds,
        threshold_split='C_cal',threshold_support=support,tie_policy='first threshold in config order',
        splits_sha256=sha256_file(a.splits),strata=strata)
    write_json(a.out,result)

def evaluate(a):
    q,d,p,model,prov=context(a); artifact=read_json(a.frozen); check_artifact(artifact,prov,q,p)
    if artifact['kind']!='frozen': raise ValueError('Frozen artifact required')
    if artifact['splits_sha256']!=sha256_file(a.splits): raise ValueError('splits.csv diverso da quello del freeze')
    npz=a.out.with_suffix('.npz')
    if npz.exists(): raise FileExistsError(npz)
    pair=annotated_pairs(a,d)
    rows,counts,scores,geo=score_split(a,d,model,q,artifact,'T',pair); results={}; dump={}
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
            return metrics(y[k],scores[c][m][k],area[k],thr[m]) if k.any() else None
        per={}
        for m in ALL_METHODS:
            per[m]=sel(use,m)
            if per[m] is not None:
                per[m]['area_support']=float(area[use&np.isfinite(scores[c][m])].sum()/area[use].sum())
        sub=use&np.isfinite(scores[c]['annotated_view'])
        same={m:sel(sub,m) for m in ALL_METHODS} if sub.any() else None
        reg={str(r):{m:sel(use&(region==r),m) for m in ALL_METHODS} for r in np.unique(region[use])}
        results[c]=dict(methods=per,same_support_as_annotated_view=same,regions=reg,known_points=int(known.sum()),
            supported_points=int(use.sum()),area_coverage=float(area[use].sum()/area[known].sum()), zero_shot_dacl_thresholds=zs)
        dump[f'{c}__use']=use; dump[f'{c}__y']=y.astype(np.int8)
        for m in ALL_METHODS: dump[f'{c}__{m}']=scores[c][m].astype(np.float32)
    np.savez_compressed(npz,source_index=d['source_index'][rows],region=region.astype(str),area=area,
        g_eff_min=geo['g_eff_min'],g_front_min=geo['g_front_min'],cos_max=geo['cos_max'],n_views=geo['n_views'],**dump)
    write_json(a.out,dict(protocol='supervised_a_v1',frozen_sha256=sha256_file(a.frozen),provenance=prov,
        split='T',results=results,npz_sha256=sha256_file(npz),splits_sha256=sha256_file(a.splits),
        limitations=['No paired bootstrap here: see supervised_diagnostics','No axis/tolerance crack metrics','No cross-bridge test']))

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
    a=parser.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    a.fun(a)

if __name__=='__main__': main()
