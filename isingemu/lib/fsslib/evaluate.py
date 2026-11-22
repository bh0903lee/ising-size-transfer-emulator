"""Evaluate already frozen FSS predictions against named held-out truth files.

No fitter/simulator is imported, no prediction is recomputed, and no model is
selected with truth. The calibration ("main") and Tc-precision ("tc") studies
(isingemu/reference/diag_calibration, diag_tc_precision) write tlarge_TARGET_L*.npz; truth_TARGET_L*
is accepted as an explicit naming alias. Joins use physical (L,T), abs tol 1e-8,
rtol zero. Each baseline retains the entire frozen prediction denominator.

--per-family-all additionally scores every frozen candidate refit (all omega,
degree, length and amplitude values) as DESCRIPTIVE sensitivity; it does not
change the selected model. --reference PATH SELECTOR LABEL scores an external
baseline (main/tc FSS_est files or a generic reference JSON) on exactly the
frozen (L,T) cells it shares with the fit, next to every baseline restricted
to the same cells; LABEL must state the reference's information budget.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np

TOLERANCE=1e-8
# Main/tc protocol: L < MAIN_LARGE_FROM are scored on 5 offsets (configs/main.json, configs/tc.json of those studies).
MAIN_LARGE_FROM=128
MAIN_SMALL_OFFSET_COUNT=5


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def _safe_output(path):
    path=Path(path).resolve()
    if path.exists():
        raise FileExistsError(f'refusing to overwrite {path}')
    return path


def _finite(value):
    return isinstance(value,(float,int,np.floating,np.integer)) and not isinstance(value,bool) and math.isfinite(value)


def _coordinates(rows):
    coordinates=[]
    for row in rows:
        L,T=row.get('L'),row.get('T')
        if not _finite(L) or not _finite(T) or L<=0 or int(L)!=L or T<=0:
            raise ValueError('invalid frozen physical L/T coordinate')
        if any(int(L)==oldL and abs(T-oldT)<=TOLERANCE for oldL,oldT in coordinates):
            raise ValueError('duplicate frozen prediction coordinate')
        coordinates.append((int(L),float(T)))
    return coordinates


def _candidate_name(entry):
    c=entry['candidate']
    if c['kind']=='poly':
        desc=f"deg{c.get('degree')}"
    else:
        desc=f"len{c.get('length')}"+('' if c.get('omega') is None else f"_amp{c.get('correction_amplitude')}")
    return f"candidate_{int(entry['index']):02d}_{c['kind']}_{desc}_omega{c.get('omega')}"


def load_frozen(path, per_family_all=False):
    with Path(path).open() as f:
        frozen=json.load(f)
    if frozen.get('schema')!='p3_small_only_fss_v1':
        raise ValueError('unsupported frozen fit schema')
    identities=[]
    if frozen.get('target'):
        identities.append(str(frozen['target']))
    for name in frozen.get('provenance',{}).get('inputs',[]):
        match=re.fullmatch(r'tsm_(.+)\.npz',Path(name).name)
        if match:
            identities.append(match.group(1))
    if not identities or len(set(identities))!=1:
        raise ValueError('frozen fit must have one consistent target identity')
    baselines={'selected_small_validation':frozen.get('predictions',[])}
    planned=_coordinates(baselines['selected_small_validation'])
    if not planned:
        raise ValueError('frozen prediction grid is empty; denominator cannot be recovered')
    for name,family in frozen.get('family_comparisons',{}).items():
        if name in baselines:
            raise ValueError('duplicate baseline name')
        rows=family.get('predictions',[])
        coords=_coordinates(rows)
        if len(coords)!=len(planned) or any(not any(L==LL and abs(T-TT)<=TOLERANCE for LL,TT in coords) for L,T in planned):
            raise ValueError('family changed the frozen prediction grid; explicit abstention rows required')
        baselines[name]=rows
    if per_family_all:
        entries=frozen.get('candidate_predictions')
        if not entries:
            raise ValueError('--per-family-all requires candidate_predictions in the frozen fit')
        for entry in entries:
            name=_candidate_name(entry)
            if name in baselines:
                raise ValueError('duplicate baseline name')
            rows=entry.get('predictions',[]); coords=_coordinates(rows)
            if len(coords)!=len(planned) or any(not any(L==LL and abs(T-TT)<=TOLERANCE for LL,TT in coords) for L,T in planned):
                raise ValueError('candidate changed the frozen prediction grid; explicit abstention rows required')
            baselines[name]=rows
    return identities[0],baselines


def offset_warnings(planned):
    """Main/tc E_U/E_m for L<128 average 5 offsets; fewer cells are not comparable."""
    counts=Counter(L for L,_ in planned)
    return [f'WARNING: L={L} has {n} planned temperatures (< {MAIN_SMALL_OFFSET_COUNT} used by main/tc for L<{MAIN_LARGE_FROM}); per-L means are not directly comparable to main FSS_est'
            for L,n in sorted(counts.items()) if L<MAIN_LARGE_FROM and n<MAIN_SMALL_OFFSET_COUNT]


def load_reference(path, selector, label, target, truth):
    """Read external reference predictions as rows {L,T,status,U4,logm2}.

    Formats: generic {'schema':'p3_reference_predictions_v1','target','predictions':[{L,T,U4,logm2}]}
    with SELECTOR '-'; main fss_TARGET.json ('pred'[TAG][L], SELECTOR 'est'|'exact');
    tc fss_TARGET.json (VARIANT/TAG, e.g. 'v2/est'). Main files carry no T: the
    temperatures are then taken, in order, from the truth grid of the same L
    (main computes both from the same Tref*(1+x) list); this is recorded.
    """
    if not str(label).strip():
        raise ValueError('reference LABEL must describe the information budget')
    path=Path(path).resolve(); digest=_sha(path)
    with path.open() as f:
        obj=json.load(f)
    if obj.get('target') is not None and str(obj['target'])!=target:
        raise ValueError(f'reference target {obj.get("target")} differs from frozen target {target}')
    rows=[]; t_source='reference file'
    if selector=='-':
        if obj.get('schema')!='p3_reference_predictions_v1' or obj.get('target')!=target:
            raise ValueError('generic reference requires schema p3_reference_predictions_v1 and matching target')
        for r in obj['predictions']:
            rows.append(dict(L=int(r['L']),T=float(r['T']),status=r.get('status','ok'),U4=r.get('U4'),logm2=r.get('logm2')))
    else:
        parts=selector.split('/')
        node=obj
        if len(parts)==2:
            node=obj.get(parts[0])
            if not isinstance(node,dict):
                raise ValueError(f'reference variant {parts[0]} missing')
        elif len(parts)!=1:
            raise ValueError('reference selector must be -, TAG or VARIANT/TAG')
        pred=(node.get('pred') or {}).get(parts[-1])
        if not isinstance(pred,dict):
            raise ValueError(f'reference tag {parts[-1]} missing')
        for key,entry in pred.items():
            L=int(key); U=list(entry['U4']); M=list(entry['logm2'])
            if 'T' in entry:
                temps=list(map(float,entry['T']))
            else:
                grid=sorted((c for c in truth if c['L']==L),key=lambda c:c['source_index'])
                if len(grid)!=len(U):
                    raise ValueError(f'reference has no T and truth grid length differs at L={L}')
                temps=[c['T'] for c in grid]; t_source='truth grid order (reference file has no T field)'
            if not len(temps)==len(U)==len(M):
                raise ValueError('reference arrays have inconsistent lengths')
            rows.extend(dict(L=L,T=t,status='ok',U4=u,logm2=m) for t,u,m in zip(temps,U,M))
    rows=[r if (_finite(r.get('U4')) and _finite(r.get('logm2'))) or r['status']!='ok' else {**r,'status':'abstain','reason':'nonfinite reference value'} for r in rows]
    _coordinates(rows)
    if _sha(path)!=digest:
        raise RuntimeError('reference changed during read')
    return rows,dict(path=str(path),sha256=digest,selector=selector,information=label,temperature_source=t_source)


def compare_reference(reference_rows, baselines, truth, planned):
    """Score reference and every baseline on the identical frozen cells shared with the reference."""
    shared=[(L,T) for L,T in planned if any(r['L']==L and abs(r['T']-T)<=TOLERANCE for r in reference_rows)]
    pick=lambda rows:[next(r for r in rows if int(r['L'])==L and abs(float(r['T'])-T)<=TOLERANCE) for L,T in shared]
    if not shared:
        return dict(n_identical_cells=0,reference=None,baselines={})
    return dict(n_identical_cells=len(shared),cells=[dict(L=L,T=T) for L,T in shared],
                reference=score_baseline(pick(reference_rows),truth),
                baselines={name:score_baseline(pick(rows),truth) for name,rows in baselines.items()})


def load_truth(paths,target):
    cells=[];sources=[];seen=set();issues=[]
    for rawpath in paths:
        path=Path(rawpath).resolve()
        if path in seen:
            raise ValueError('duplicate truth input file')
        seen.add(path)
        match=re.fullmatch(r'(?:tlarge|truth)_(.+)_L(\d+)\.npz',path.name)
        if not match or match.group(1)!=target:
            raise ValueError(f'truth filename target does not match frozen target {target}: {path.name}')
        size=int(match.group(2))
        if size<=0:
            raise ValueError('invalid truth lattice size')
        if not path.exists():
            sources.append(dict(path=str(path),sha256=None,status='missing'))
            issues.append(dict(kind='missing_truth_file',path=str(path),L=size));continue
        digest=_sha(path)
        with np.load(path,allow_pickle=False) as z:
            required=('T','truth_m2c','truth_m4c','truth_rhat_m2','truth_ess_m2')
            if any(k not in z for k in required):
                raise ValueError(f'missing required truth arrays: {path}')
            T,m2,m4,rhat,ess=(np.asarray(z[k],float) for k in required)
            if T.ndim!=1 or not np.isfinite(T).all() or np.any(T<=0) or m2.ndim!=2 or m4.shape!=m2.shape or m2.shape[0]!=len(T) or m2.shape[1]<2 or rhat.shape!=T.shape or ess.shape!=T.shape:
                raise ValueError(f'invalid truth schema: {path}')
            if 'target' in z and str(z['target'].item())!=target:
                raise ValueError('truth embedded target differs from filename')
            if 'L' in z and int(z['L'].item())!=size:
                raise ValueError('truth embedded size differs from filename')
            for i,temp in enumerate(T):
                if any(c['L']==size and abs(c['T']-temp)<=TOLERANCE for c in cells):
                    raise ValueError('duplicate truth physical L/T coordinate')
                a,b=m2[i],m4[i]
                valid=bool(np.isfinite(a).all() and np.isfinite(b).all() and np.all(a>=0) and np.all(a<=1) and np.all(b>=0) and np.all(b<=1) and np.all(b>=a*a-1e-7) and np.all(b<=a+1e-7) and a.mean()>0)
                mixed=bool(np.isfinite(rhat[i]) and np.isfinite(ess[i]) and rhat[i]<1.1 and ess[i]>=100)
                status='resolved' if valid and mixed else ('unresolved' if valid else 'invalid_moments')
                mean2=float(a.mean()) if valid else None
                cell=dict(L=size,T=float(temp),status=status,source=str(path),source_index=i,
                          rhat_m2=float(rhat[i]) if np.isfinite(rhat[i]) else None,
                          ess_m2=float(ess[i]) if np.isfinite(ess[i]) else None)
                if valid:
                    cell.update(U4=float(1-b.mean()/(3*mean2**2)),logm2=float(np.log(mean2)))
                cells.append(cell)
        if _sha(path)!=digest:
            raise RuntimeError(f'truth input changed during read: {path}')
        sources.append(dict(path=str(path),sha256=digest,status='read'))
    return cells,sources,issues


def _summary(rows):
    resolved=[r for r in rows if r['status']=='scored']
    mean=lambda key: float(np.mean([r[key] for r in resolved])) if resolved else None
    return dict(n_planned=len(rows),n_scored=len(resolved),n_unscored=len(rows)-len(resolved),
                all_planned_cells_resolved=len(resolved)==len(rows),status_counts=dict(Counter(r['status'] for r in rows)),
                mean_abs_U4=mean('abs_U4'),mean_relative_m2=mean('relative_m2'),mean_abs_logm2=mean('abs_logm2'),
                mean_scope='conditional on scored cells; not a complete-grid score unless all planned cells resolve')


def score_baseline(predictions,truth):
    cells=[]
    for pred in predictions:
        L,T=int(pred['L']),float(pred['T'])
        matching=[t for t in truth if t['L']==L and abs(t['T']-T)<=TOLERANCE]
        if len(matching)>1:
            raise ValueError('ambiguous truth match at tolerance boundary')
        actual=matching[0] if matching else None
        cell=dict(L=L,T=T,prediction_status=pred.get('status'),truth_status=actual['status'] if actual else 'missing',
                  abs_U4=None,relative_m2=None,abs_logm2=None,delta_U4=None,delta_logm2=None)
        if actual:
            cell.update(truth_source=actual['source'],truth_source_index=actual['source_index'],matched_truth_T=actual['T'])
        if pred.get('status')!='ok':
            cell.update(status='prediction_abstention',reason=pred.get('reason','prediction not available'))
        elif not _finite(pred.get('U4')) or not _finite(pred.get('logm2')) or pred['U4']>2/3+1e-8 or pred['logm2']>1e-8:
            cell.update(status='prediction_invalid',reason='invalid predicted moments')
        elif math.log(3)+math.log1p(-pred['U4'])+pred['logm2']>1e-7:
            cell.update(status='prediction_invalid',reason='infeasible bounded moments: implied m4 exceeds m2')
        elif actual is None:
            cell.update(status='truth_missing',reason='no physical L/T match within absolute tolerance')
        elif actual['status']!='resolved':
            cell.update(status='truth_unresolved',reason=actual['status'])
        else:
            du=pred['U4']-actual['U4'];dm=pred['logm2']-actual['logm2']
            if dm>700:
                cell.update(status='prediction_invalid',reason='nonfinite relative error')
            else:
                cell.update(status='scored',delta_U4=float(du),abs_U4=float(abs(du)),
                            delta_logm2=float(dm),abs_logm2=float(abs(dm)),relative_m2=float(abs(math.expm1(dm))),
                            predicted_U4=pred['U4'],predicted_logm2=pred['logm2'],truth_U4=actual['U4'],truth_logm2=actual['logm2'])
        cells.append(cell)
    return dict(**_summary(cells),cells=cells,
                per_L={str(L):_summary([r for r in cells if r['L']==L]) for L in sorted(set(r['L'] for r in cells))})


def run(fit_path,truth_paths,output_path,per_family_all=False,references=None):
    output_path=_safe_output(output_path);started=time.monotonic()
    fit_path=Path(fit_path).resolve();fit_hash=_sha(fit_path)
    target,baselines=load_frozen(fit_path,per_family_all)
    truth,sources,issues=load_truth(truth_paths,target)
    results={name:score_baseline(predictions,truth) for name,predictions in baselines.items()}
    requested=_coordinates(baselines['selected_small_validation'])
    warnings=offset_warnings(requested)
    reference_results={}
    for path,selector,label in references or []:
        rows,meta=load_reference(path,selector,label,target,truth)
        if label in reference_results:
            raise ValueError('duplicate reference label')
        reference_results[label]=dict(**meta,**compare_reference(rows,baselines,truth,requested))
    unused=[dict(L=c['L'],T=c['T'],source=c['source'],source_index=c['source_index']) for c in truth if not any(c['L']==L and abs(c['T']-T)<=TOLERANCE for L,T in requested)]
    result=dict(schema='p3_frozen_fss_evaluation_v1',target=target,
                status='complete' if all(r['all_planned_cells_resolved'] for r in results.values()) else 'partial',
                baselines=results,input_issues=issues,unused_truth_cells=unused,warnings=warnings,
                descriptive_only_baselines=[n for n in results if n.startswith('candidate_')],
                reference_comparisons=reference_results,
                protocol=dict(temperature_absolute_tolerance=TOLERANCE,temperature_relative_tolerance=0,
                    truth_mixing='rhat_m2 < 1.1 and ess_m2 >= 100',denominator='entire frozen requested prediction grid',
                    selection='none; selected_small_validation denotes a decision already made in the frozen fit; candidate_* rows are descriptive sensitivity only',
                    references='scored only on frozen (L,T) cells shared with the reference; status of reference not used for selection',
                    uncertainty='No interval comparisons: fit GP SD omits parameter uncertainty and model discrepancy'),
                provenance=dict(fit=dict(path=str(fit_path),sha256=fit_hash),truth=sources,code_sha256=_sha(__file__),
                    interpreter=sys.executable,numpy_version=np.__version__,elapsed_seconds=time.monotonic()-started))
    if _sha(fit_path)!=fit_hash:
        raise RuntimeError('frozen fit changed during evaluation')
    for source in sources+list(reference_results.values()):
        if source.get('status','read')=='read' and source.get('sha256') and _sha(source['path'])!=source['sha256']:
            raise RuntimeError('truth changed during evaluation')
    payload=json.dumps(result,indent=2,allow_nan=False)+'\n'
    output_path.mkdir(exist_ok=False)
    with (output_path/'results.json').open('x') as f:
        f.write(payload)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit',required=True,help='frozen small-only FSS JSON; predictions never recomputed')
    parser.add_argument('--truth',required=True,nargs='+',help='tlarge_TARGET_L*.npz held-out files')
    parser.add_argument('--output',required=True,help='NEW directory outside original experiments; parent must exist')
    parser.add_argument('--per-family-all',action='store_true',help='also score every frozen candidate refit (descriptive only)')
    parser.add_argument('--reference',nargs=3,action='append',metavar=('PATH','SELECTOR','LABEL'),
                        help="external baseline on identical cells; SELECTOR '-' (generic), 'est'/'exact' (main fss), 'v2/est' (tc fss); LABEL states its information budget")
    args=parser.parse_args(argv)
    result=run(args.fit,args.truth,args.output,args.per_family_all,args.reference)
    for w in result['warnings']:
        print(w,file=sys.stderr)
    print(json.dumps(dict(status=result['status'],target=result['target'],output=str(Path(args.output).resolve()))))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
