"""Adaptive, bracketed minimization of measured vertical XSR size."""
import json
import numpy as np
from scipy.stats import t


XSR_EXTENSION_MM = 0.2


class NoXSRMinimum(ValueError):
    """A completed scan found no actionable XSR minimum."""


def historical_sem_floor(directory,machine,*,legacy_directory=None):
    """Use recent ten-update precision and independently verified prediction errors."""
    sems=[];errors=[]
    # Filenames contain target first; order by the timestamp suffix instead.
    candidates={p.name:p for p in legacy_directory.glob('bump_*.xsr.json')} if legacy_directory else {}
    for pattern in ('bump_*.xsr.json','[0-9][0-9][0-9][0-9]/bump_*.xsr.json'):
        candidates.update((p.name,p) for p in directory.glob(pattern))
    paths=sorted(candidates.values(),key=lambda p:p.name.rsplit('_',3)[-3:],reverse=True)
    for path in paths:
        try:
            with path.open(encoding='utf-8') as f:record=json.load(f)
            if not isinstance(record,dict) or record.get('schema')!='dr-bump-xsr-history-1' or record['machine']!=machine:continue
            sem=float(record['median_sem_um']);error=float(record['verification_error_um'])
            if not np.isfinite([sem,error]).all() or sem<0:continue
        except (OSError,ValueError,KeyError,TypeError):continue
        sems.append(sem);errors.append(abs(error))
        if len(sems)==20:break
    if not sems:return 0.
    # For independent means the difference includes noise from both measurements.
    repeatability=1.4826*np.median(errors)/np.sqrt(2) if len(errors)>=3 else 0.
    return float(max(np.median(sems),repeatability))


def vertex_interval(coeff,cov,dof):
    """Invert the two-sided 95% t-test on the derivative at each displacement."""
    a,b=coeff[:2];q=t.ppf(.975,dof)**2
    polynomial=[4*(a*a-q*cov[0,0]),4*(a*b-q*cov[0,1]),b*b-q*cov[1,1]]
    if a<=0 or polynomial[0]<=0:return None
    roots=np.roots(polynomial)
    if not np.isreal(roots).all():return None
    return sorted(roots.real.tolist())


def size_fit(points,bounds,sem_floor,*,unit="mm"):
    """Fit the measured size squared against a displacement or current offset."""
    x=np.array([p[f'amplitude_{unit}'] for p in points]);y=np.array([p['xsr']['mean'] for p in points])
    err=np.array([p['xsr']['sem'] for p in points])
    if len(x)<5 or len(np.unique(x))<3 or not np.isfinite(np.r_[x,y,err]).all() or (y<=0).any() or (err<0).any():
        raise ValueError('Need five valid XSR measurements for a size-squared fit')
    err=np.maximum(err,max(sem_floor,float(np.median(y))*5.e-7))
    uncertainty=2*y*err
    matrix=np.column_stack((x*x,x,np.ones(len(x))))/uncertainty[:,None]
    coeff,_,rank,_=np.linalg.lstsq(matrix,y*y/uncertainty,rcond=1.e-10)
    if rank!=3:raise ValueError('Rank-deficient XSR fit')
    residual=(np.polyval(coeff,x)-y*y)/uncertainty
    scale=max(float(residual@residual)/(len(x)-3),1.)
    covariance=np.linalg.inv(matrix.T@matrix)*scale
    a,b=coeff[:2]
    best=float(-b/(2*a)) if a>0 else None
    low=max(min(x),bounds[0]);high=min(max(x),bounds[1])
    grid=np.linspace(low,high,201);size2=np.polyval(coeff,grid)
    if np.any(size2<=0):raise ValueError('Unphysical fitted XSR size')
    bracketed=best is not None and low<best<high
    ci=vertex_interval(coeff,covariance,len(x)-3)
    i,j=int(np.argmin(y)),int(np.argmax(y))
    curvature_resolved=bool(a>2*np.sqrt(covariance[0,0]))
    flat=y[j]-y[i]<=2*np.hypot(err[i],err[j]) and not (bracketed and curvature_resolved)
    return dict(coefficients_size_squared=coeff,covariance=covariance,
                predicted_size_um=float(np.sqrt(np.polyval(coeff,best))) if bracketed else None,
                bracketed=bracketed,flat=bool(flat),point_count=len(x),
                curvature_resolved=curvature_resolved,covariance_scale=scale,
                typical_sem_um=float(np.median(err)),sem_floor_um=sem_floor,
                **{f'best_{unit}':best, f'ci95_{unit}':ci, f'amplitude_{unit}':grid},size_um=np.sqrt(size2),weighted_residual=residual,
                method='weighted quadratic in sigma_y squared')


def fit_size(points,amplitude_mm,bounds_mm=None):
    """Strict fit used by callers requesting a resolved, bracketed minimum."""
    fit=size_fit(points,(-amplitude_mm,amplitude_mm) if bounds_mm is None else bounds_mm,
                 float(np.median([p['xsr']['sem'] for p in points])) if points else 0.)
    if not fit['curvature_resolved']:raise ValueError('XSR fit has no resolved positive curvature')
    if not fit['bracketed']:raise ValueError('XSR minimum is not bracketed inside the measured scan range')
    return fit


def best_measured_command(points,unit="mm"):
    # Reapply the requested amplitude that actually produced the lowest XSR.
    point=min(points,key=lambda p:(p['xsr']['mean'],abs(p[f'requested_amplitude_{unit}'])))
    return float(point[f'requested_amplitude_{unit}'])


def next_xsr_point(fit,points,blocked,*,unit="mm",extension=XSR_EXTENSION_MM):
    """Extend a falling, lowest measured endpoint; otherwise verify the optimum."""
    if fit['flat']:raise NoXSRMinimum('Flat XSR scan: no improvement resolved above measurement noise')
    ordered=sorted(points,key=lambda p:p[f'requested_amplitude_{unit}'])
    interior_min=min(p['xsr']['mean'] for p in ordered[1:-1])
    best_command=best_measured_command(points,unit)
    for direction,endpoint in ((-1,ordered[0]),(1,ordered[-1])):
        command=endpoint[f'requested_amplitude_{unit}']
        size=endpoint['xsr']['mean']
        # A sampled minimum inside the range (including a tied minimum)
        # already provides the far side of the valley.
        if command!=best_command or size>=interior_min or np.isclose(size,interior_min,rtol=1.e-9,atol=0.):
            continue
        candidate=float(command+direction*extension)
        if any(-1.e-9<=direction*(b-command)<=extension+1.e-9 for b in blocked):
            return best_command,'measured optimum'
        return candidate,'edge'
    if fit['bracketed']:return None
    return best_command,'measured optimum'
