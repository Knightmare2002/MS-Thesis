"""Post-hoc diagnostics of supervised Direction A: gain vs resolution/incidence and angle-vs-distance credit.

Reads ONLY the eval_T.npz written by `supervised_direction_a evaluate` (never the observation log).
Bootstrap = paired resampling of REGIONS; NLL, Brier, F1, IoU are additive per region, so the CI is exact
and fast. AP is reported as a point estimate only. gain > 0 always means "candidate better":
gain = ref - cand for NLL/Brier, cand - ref for F1/IoU.

  python -m damage3d.supervised_diagnostics strata --npz eval_T.npz --frozen frozen.json --by g_eff \
      --candidate censored --references max mean llr best_view --bootstrap 1000 --out strata_g.json
  python -m damage3d.supervised_diagnostics attribution --variant effective=e/eval_T.npz,e/frozen.json \
      --variant distance=d/eval_T.npz,d/frozen.json --variant angle=a/eval_T.npz,a/frozen.json --out attr.json
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from .classes import DAMAGE_CLASSES
from .experiment_data import read_json, write_json
from .run_state import sha256_file

SIGN = {'nll': -1.0, 'brier': -1.0, 'f1': 1.0, 'iou': 1.0}


def ap_step(y, s, w):
    pos = float(w[y == 1].sum())
    if pos <= 0 or len(y) == 0:
        return None
    o = np.argsort(-s, kind='stable'); ss, yy, ww = s[o], y[o], w[o]
    ends = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]
    ct = np.cumsum(ww * yy)[ends]; cw = np.cumsum(ww)[ends]
    return float(np.sum(np.diff(np.r_[0., ct / pos]) * (ct / cw)))


def terms(y, s, thr, w):
    s = np.clip(s, 1e-7, 1 - 1e-7); pred = s >= thr
    return np.column_stack([w, w * (-y * np.log(s) - (1 - y) * np.log1p(-s)), w * (s - y) ** 2,
                            w * ((y == 1) & pred), w * ((y == 0) & pred), w * ((y == 1) & ~pred)])


def cells(region, bins, K, T):
    R = int(region.max()) + 1; flat = region * K + bins
    return np.stack([np.bincount(flat, weights=T[:, t], minlength=R * K).reshape(R, K) for t in range(T.shape[1])], -1)


def metric_vec(S):
    with np.errstate(divide='ignore', invalid='ignore'):
        W = S[..., 0]; tp, fp, fn = S[..., 3], S[..., 4], S[..., 5]
        return {'nll': S[..., 1] / W, 'brier': S[..., 2] / W, 'f1': 2 * tp / (2 * tp + fp + fn), 'iou': tp / (tp + fp + fn)}


def gains(Sc, Sr, mult):
    a = (Sc * mult[:, None, None]).sum(0); b = (Sr * mult[:, None, None]).sum(0)
    mc, mr = metric_vec(a), metric_vec(b)
    return {k: SIGN[k] * (mc[k] - mr[k]) for k in SIGN}, a[:, 0]


def slope(gain, W):
    ok = np.isfinite(gain) & (W > 0)
    if ok.sum() < 3:
        return np.nan
    x = np.arange(len(gain), dtype=float)[ok]; w = W[ok]; y = gain[ok]
    xc = x - np.average(x, weights=w)
    return float(np.sum(w * xc * y) / np.sum(w * xc * xc))


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.quantile(v, [.025, .975])] if len(v) >= 20 else None


def analyse(yc, sc, tc, yr, sr, tr, w, region, bins, K, B, seed, ordered):
    """Candidate vs reference on identical points; per bin gains with region-bootstrap CI."""
    _, rid = np.unique(region, return_inverse=True)
    Sc = cells(rid, bins, K, terms(yc, sc, tc, w)); Sr = cells(rid, bins, K, terms(yr, sr, tr, w))
    R = Sc.shape[0]; rng = np.random.default_rng(seed)
    g0, W0 = gains(Sc, Sr, np.ones(R))
    boots = {k: [] for k in SIGN}; sl = {k: [] for k in SIGN}
    for _ in range(B):
        g, W = gains(Sc, Sr, np.bincount(rng.integers(0, R, R), minlength=R).astype(float))
        for k in SIGN:
            boots[k].append(g[k])
            if ordered:
                sl[k].append(slope(g[k], W))
    glob0, _ = gains(Sc.sum(1, keepdims=True), Sr.sum(1, keepdims=True), np.ones(R))
    out = {'n_regions': int(R), 'n_points': int(len(yc)), 'metrics': {}}
    for k in SIGN:
        arr = np.array(boots[k]) if B else np.empty((0, K))
        out['metrics'][k] = {
            'gain_per_bin': g0[k].tolist(),
            'ci95_per_bin': [ci(arr[:, i]) if B else None for i in range(K)],
            'gain_overall': float(glob0[k][0]),
            'slope_gain_vs_bin': slope(g0[k], W0) if ordered else None,
            'ci95_slope': ci(sl[k]) if (ordered and B) else None}
    out['bin_area'] = W0.tolist()
    return out


def load(npz_path):
    with np.load(npz_path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def bin_defs(z, strata, by, c=None):
    if by == 'all':                                    # single bin: overall gain with region-bootstrap CI
        return np.zeros(len(z['region']), int), 1, False
    if by == 'g_eff_gmean':
        e = strata['g_eff_gmean_edges']
        return np.digitize(z['g_eff_gmean'], e), len(e) + 1, True
    if by == 'censored_share':
        e = strata['censored_share_edges'][c]
        return np.digitize(z[f'{c}__censored_share'], e), len(e) + 1, True
    gi = np.digitize(z['g_eff_min'], strata['g_eff_edges'])
    gd = np.digitize(z['g_front_min'], strata['g_front_edges'])
    inc = np.digitize(np.rad2deg(np.arccos(np.clip(z['cos_max'], 0, 1))), strata['incidence_edges'])
    if by == 'g_eff':
        return gi, len(strata['g_eff_edges']) + 1, True
    if by == 'distance':
        return gd, len(strata['g_front_edges']) + 1, True
    if by == 'incidence':
        return inc, len(strata['incidence_edges']) + 1, True
    ni = len(strata['incidence_edges']) + 1
    return gd * ni + inc, (len(strata['g_front_edges']) + 1) * ni, False


def zone_masks(region, zones):
    out = {'ALL': np.ones(len(region), bool)}
    if zones:
        for zname in sorted(set(zones.values())):
            out[zname] = np.array([zones.get(str(r)) == zname for r in region])
    return out


def cmd_strata(a):
    z, fr = load(a.npz), read_json(a.frozen)
    zones = read_json(a.zones) if a.zones else None
    if a.by in ('g_eff_gmean', 'censored_share') and f'{a.by}_edges' not in fr['strata']:
        raise ValueError(f'{a.by}: frozen file without these edges; re-run supervised_direction_a freeze')
    if fr.get('degradation') != read_json(a.npz.with_suffix('.json')).get('degradation'):
        raise ValueError('npz and frozen file come from different degradation levels')
    res = {'by': a.by, 'npz_sha256': sha256_file(a.npz), 'frozen_sha256': sha256_file(a.frozen),
           'edges': fr['strata'], 'degradation': fr.get('degradation'), 'candidate': a.candidate, 'bootstrap': a.bootstrap,
           'note': 'bins ordered from best to worst resolution/incidence; slope>0 = gain grows as it worsens', 'classes': {}}
    for c in DAMAGE_CLASSES:
        if f'{c}__use' not in z:
            continue
        bins, K, ordered = bin_defs(z, fr['strata'], a.by, c)
        use, y = z[f'{c}__use'], z[f'{c}__y'].astype(float); res['classes'][c] = {}
        for zn, zm in zone_masks(z['region'], zones).items():
            res['classes'][c][zn] = {}
            for ref in a.references:
                ok = use & zm & np.isfinite(z[f'{c}__{a.candidate}']) & np.isfinite(z[f'{c}__{ref}'])
                if ok.sum() == 0 or len(np.unique(y[ok])) < 2 or len(np.unique(z['region'][ok])) < 2:
                    res['classes'][c][zn][ref] = {'status': 'insufficient support'}; continue
                if fr['thresholds'][c][a.candidate] is None or fr['thresholds'][c][ref] is None:
                    res['classes'][c][zn][ref] = {'status': 'no C_cal threshold (not evaluable at this degradation level)'}
                    continue
                r = analyse(y[ok], z[f'{c}__{a.candidate}'][ok], fr['thresholds'][c][a.candidate],
                            y[ok], z[f'{c}__{ref}'][ok], fr['thresholds'][c][ref], z['area'][ok],
                            z['region'][ok], bins[ok], K, a.bootstrap, a.seed, ordered)
                r['ap_per_bin'] = {m: [ap_step(y[ok][bins[ok] == k], z[f'{c}__{m}'][ok][bins[ok] == k],
                                              z['area'][ok][bins[ok] == k]) for k in range(K)]
                                   for m in (a.candidate, ref)}
                res['classes'][c][zn][ref] = r
    write_json(a.out, res)


def cmd_attribution(a):
    V = {}
    for item in a.variant:
        name, rest = item.split('=', 1); npz, frozen = rest.split(',', 1)
        V[name] = (load(npz), read_json(frozen))
    need = {'effective', 'distance', 'angle'}
    if not need <= V.keys():
        raise ValueError('Provide variants effective, distance, angle.')
    base = V['effective'][0]
    for n in need:
        if not np.array_equal(V[n][0]['source_index'], base['source_index']):
            raise ValueError('Variants must be evaluated on the same T points.')
    zones = read_json(a.zones) if a.zones else None
    pairs = {'total_gain_vs_reference': (('effective', a.candidate), ('effective', a.reference)),
             'angle_added_to_distance': (('effective', a.candidate), ('distance', a.candidate)),
             'distance_added_to_angle': (('effective', a.candidate), ('angle', a.candidate)),
             'distance_only_vs_reference': (('distance', a.candidate), ('effective', a.reference)),
             'angle_only_vs_reference': (('angle', a.candidate), ('effective', a.reference))}
    res = {'reference': a.reference, 'candidate': a.candidate, 'bootstrap': a.bootstrap,
           'note': 'distance variant ignores cos(theta); angle variant freezes the frontal GSD at the reference value', 'classes': {}}
    for c in DAMAGE_CLASSES:
        if f'{c}__use' not in base:
            continue
        y = base[f'{c}__y'].astype(float); res['classes'][c] = {}
        for zn, zm in zone_masks(base['region'], zones).items():
            res['classes'][c][zn] = {}
            for label, ((va, ma), (vb, mb)) in pairs.items():
                sa, sb = V[va][0][f'{c}__{ma}'], V[vb][0][f'{c}__{mb}']
                ok = base[f'{c}__use'] & zm & np.isfinite(sa) & np.isfinite(sb)
                if ok.sum() == 0 or len(np.unique(y[ok])) < 2 or len(np.unique(base['region'][ok])) < 2:
                    res['classes'][c][zn][label] = {'status': 'insufficient support'}; continue
                r = analyse(y[ok], sa[ok], V[va][1]['thresholds'][c][ma], y[ok], sb[ok], V[vb][1]['thresholds'][c][mb],
                            base['area'][ok], base['region'][ok], np.zeros(ok.sum(), int), 1, a.bootstrap, a.seed, False)
                res['classes'][c][zn][label] = r
    write_json(a.out, res)


def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out

def paired_nll(loss_difference,area):
    """Conditional inference on fixed predictions. Flip whole spatial units, not points."""
    D=np.asarray(loss_difference,float); W=np.asarray(area,float)
    use=W>0; D=D[use]; W=W[use]
    if len(W)<2: raise ValueError('Insufficient independent spatial units')
    rng=np.random.default_rng(2027); observed=abs(D.sum()); n=len(D)
    if n<=15:
        signs=1-2*((np.arange(2**n)[:,None]>>np.arange(n))&1)
        p=float(np.mean(abs(signs@D)>=observed-1e-14*max(observed,1e-15)))
    else:
        exceed=0; draws=65535
        for start in range(0,draws,1024):
            signs=2*rng.integers(0,2,(min(1024,draws-start),n))-1
            exceed+=int(np.sum(abs(signs@D)>=observed-1e-14*max(observed,1e-15)))
        p=(1+exceed)/(1+draws)
    idx=rng.integers(n,size=(10000,n))
    return dict(delta_nll=float(D.sum()/W.sum()),ci95=np.quantile(D[idx].sum(1)/W[idx].sum(1),[.025,.975]).tolist(),
                p_raw=p,units=n,positive_units=int((D>0).sum()))

def cmd_oof(a):
    import hashlib
    import time
    if a.out.exists(): raise FileExistsError(a.out)
    plan=read_json(a.plan); ph=sha256_file(a.plan)
    if plan['kind']!='direction_a_oof_1' or set(plan['classes'])!=set(DAMAGE_CLASSES):
        raise ValueError('Unexpected OOF protocol')
    variants=('effective','constant'); folds={}; evidence={}
    report=dict(plan_sha256=ph,primary=plan['primary'],inference=plan['inference'],
                secondary=plan['secondary'],classes={},inputs=evidence)
    for k in range(4):
        expected={g for g,v in plan['group_bin'].items() if v==k}
        meta=[]
        for v in variants:
            prefix=a.plan.parent/f'cv_{k}_{v}'
            ev=Path(str(prefix)+'_eval.json'); npz=ev.with_suffix('.npz')
            fr=Path(str(prefix)+'_frozen.json'); f=read_json(fr); e=read_json(ev)
            prov=dict(plan['provenance'],plan_sha256=ph,fold=k,variant=v)
            if (e['provenance']!=prov or f['provenance']!=prov or e['split']!='T'
                or e['degradation'] is not None or f['geometry']['mode']!=v
                or e['splits_sha256']!=plan['splits_sha256'] or e['frozen_sha256']!=sha256_file(fr)
                or e['npz_sha256']!=sha256_file(npz)): raise ValueError(f'Artifact mismatch: {ev}')
            with np.load(npz,allow_pickle=False) as z:
                ids=z['source_index']; reg=z['region']; area=z['area']
                if (set(np.unique(reg))!=expected or hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()!=plan['test_ids_sha256'][str(k)]):
                    raise ValueError(f'Unexpected held-out groups or points: {ev}')
                if meta and not all(np.array_equal(x,y) for x,y in zip(meta,(reg,area))):
                    raise ValueError('Non-paired region/area arrays')
                meta=[reg,area]
            folds[k,v]=(npz,f['thresholds'])
            evidence[k,v]=e['npz_sha256']
        print(f"[{time.strftime('%F %T')}] Verified fold {k}: {len(ids):,} points, {len(expected)} groups",flush=True)
    report['inputs']={f'{k}/{v}':h for (k,v),h in evidence.items()}
    for c in DAMAGE_CLASSES:
        rows=[]; region_terms={}; by_fold={}; support={}
        for k in range(4):
            ep,et=folds[k,'effective']; cp,ct=folds[k,'constant']
            with np.load(ep,allow_pickle=False) as e,np.load(cp,allow_pickle=False) as b:
                y=e[c+'__y']; use=e[c+'__use']
                if not np.array_equal(y,b[c+'__y']) or not np.array_equal(use,b[c+'__use']):
                    raise ValueError('Different labels/support between variants')
                se=e[c+'__censored'][use]; sc=b[c+'__censored'][use]; y=y[use]
                w=e['area'][use]; reg=e['region'][use]
                if not (len(y) and np.isfinite(se).all() and np.isfinite(sc).all() and np.isin(y,[0,1]).all()):
                    raise ValueError('Invalid common support')
                support[str(k)]=dict(positive=int((y==1).sum()),negative=int((y==0).sum()),
                    positive_groups=np.unique(reg[y==1]).tolist(),positive_area=float(w[y==1].sum()),
                    negative_area=float(w[y==0].sum()))
                ea=terms(y,se,et[c]['censored'],w); ca=terms(y,sc,ct[c]['censored'],w)
                for g in np.unique(reg):
                    mask=reg==g
                    region_terms[str(g)]=[float((ca[mask,1]-ea[mask,1]).sum()),float(w[mask].sum())]
                by_fold[str(k)]=float((ca[:,1]-ea[:,1]).sum()/w.sum())
                rows.append((y,w,se,sc,ea.sum(0),ca.sum(0)))
        per_unit={}
        for g,values in region_terms.items():
            u=plan['group_unit'][g]; per_unit.setdefault(u,np.zeros(2)); per_unit[u]+=values
        r=paired_nll(*np.array(list(per_unit.values())).T); r['delta_nll_by_fold']=by_fold
        r['support_by_fold']=support
        r['region_delta_and_area']={g:[d/w,w] for g,(d,w) in region_terms.items()}
        y,w=(np.concatenate([row[j] for row in rows]) for j in (0,1))
        for j,v in enumerate(variants):
            sums=np.sum([row[4+j] for row in rows],axis=0)
            r[v]=dict(nll=float(sums[1]/sums[0]),ap=ap_step(y,np.concatenate([row[2+j] for row in rows]),w),
                      f1=float(metric_vec(sums)['f1']))
        r['n_points']=len(y); r['area']=float(w.sum()); report['classes'][c]=r
        print(f"[{time.strftime('%F %T')}] {c}: delta NLL {r['delta_nll']:+.6f}, p={r['p_raw']:.4g}",flush=True)
    adjusted=holm([report['classes'][c]['p_raw'] for c in DAMAGE_CLASSES])
    for c,p in zip(DAMAGE_CLASSES,adjusted): report['classes'][c]['p_holm']=float(p)
    write_json(a.out,report)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('strata')
    s.add_argument('--npz', type=Path, required=True); s.add_argument('--frozen', type=Path, required=True)
    s.add_argument('--by', choices=('all', 'g_eff', 'g_eff_gmean', 'censored_share', 'distance', 'incidence', 'cells'), required=True)
    s.add_argument('--candidate', default='censored'); s.add_argument('--references', nargs='+', default=['max', 'mean', 'llr', 'best_view'])
    s.add_argument('--zones', type=Path); s.add_argument('--bootstrap', type=int, default=1000)
    s.add_argument('--seed', type=int, default=0); s.add_argument('--out', type=Path, required=True)
    t = sub.add_parser('attribution')
    t.add_argument('--variant', action='append', required=True, help='name=eval_T.npz,frozen.json')
    t.add_argument('--candidate', default='censored'); t.add_argument('--reference', default='max')
    t.add_argument('--zones', type=Path); t.add_argument('--bootstrap', type=int, default=1000)
    t.add_argument('--seed', type=int, default=0); t.add_argument('--out', type=Path, required=True)
    o=sub.add_parser('oof')
    o.add_argument('--plan',type=Path,required=True); o.add_argument('--out',type=Path,required=True)
    a = ap.parse_args(argv)
    if a.cmd=='oof':
        cmd_oof(a); return 0
    (cmd_strata if a.cmd == 'strata' else cmd_attribution)(a)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
