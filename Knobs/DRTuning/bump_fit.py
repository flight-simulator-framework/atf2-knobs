"""Adaptive, bracketed minimization of measured vertical XSR size."""
import json
import numpy as np
from scipy.stats import t


XSR_EXTENSION_MM = 0.2
MIN_XSR_EXTENSION_MM = 0.025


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


def size_fit(points,bounds,sem_floor):
    x=np.array([p['amplitude_mm'] for p in points]);y=np.array([p['xsr']['mean'] for p in points])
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
    return dict(coefficients_size_squared=coeff,covariance=covariance,best_mm=best,
                predicted_size_um=float(np.sqrt(np.polyval(coeff,best))) if bracketed else None,
                bracketed=bracketed,flat=bool(flat),ci95_mm=ci,point_count=len(x),
                curvature_resolved=curvature_resolved,covariance_scale=scale,
                typical_sem_um=float(np.median(err)),sem_floor_um=sem_floor,
                amplitude_mm=grid,size_um=np.sqrt(size2),weighted_residual=residual,
                method='weighted quadratic in sigma_y squared')


def fit_size(points,amplitude_mm,bounds_mm=None):
    """Strict fit used by callers requesting a resolved, bracketed minimum."""
    fit=size_fit(points,(-amplitude_mm,amplitude_mm) if bounds_mm is None else bounds_mm,
                 float(np.median([p['xsr']['sem'] for p in points])) if points else 0.)
    if not fit['curvature_resolved']:raise ValueError('XSR fit has no resolved positive curvature')
    if not fit['bracketed']:raise ValueError('XSR minimum is not bracketed inside the measured scan range')
    return fit


def best_measured_command(points):
    # Reapply the requested amplitude that actually produced the lowest XSR.
    point=min(points,key=lambda p:(p['xsr']['mean'],abs(p['requested_amplitude_mm'])))
    return float(point['requested_amplitude_mm'])


def next_xsr_point(fit,points,selected,step,blocked):
    """Choose a probe, return None for a fitted optimum, or select the best measured command."""
    x=np.array([p['amplitude_mm'] for p in points])
    requested=np.array([p['requested_amplitude_mm'] for p in points])
    low,high=selected['bounds_mm'];center=(low+high)/2
    if fit['flat']:raise NoXSRMinimum('Flat XSR scan: no improvement resolved above measurement noise')
    best=fit['best_mm'];ci=fit['ci95_mm'];bracketed=fit['bracketed']
    # For a monotone scan, the best observed endpoint determines which side to test.
    edge_estimate=best if best is not None else x[np.argmin([p['xsr']['mean'] for p in points])]
    side=1 if edge_estimate>center else -1
    edge=high if side==1 else low
    near_edge=side*(edge-edge_estimate)<=min(step,(high-low)/8)+1.e-10
    expanded=any(p['phase']=='edge' for p in points)
    def new_point(candidate):
        return not np.any(np.isclose(candidate,np.r_[requested,blocked],atol=1.e-6,rtol=0.))
    outer=np.sort(requested)
    def extension(direction):
        start=float(outer[-1] if direction>0 else outer[0])
        gaps=[direction*(v-start) for v in blocked if direction*(v-start)>=-1.e-9]
        increment=XSR_EXTENSION_MM
        if gaps and min(gaps)<=increment+1.e-9:
            increment=min(gaps)/2
        candidate=start+direction*increment
        if increment>=MIN_XSR_EXTENSION_MM-1.e-9 and new_point(candidate):
            return float(candidate),'edge'

    if near_edge and not expanded and len(points)<7:
        probe=extension(side)
        if probe:return probe
        candidate=float(np.mean(outer[-2:] if side==1 else outer[:2]))
        if bracketed and new_point(candidate) and not any(p['phase']=='edge check' for p in points):
            return candidate,'edge check'

    precise=bracketed and ci is not None and ci[0]>=min(x) and ci[1]<=max(x) and max(best-ci[0],ci[1]-best)<=.05
    if precise:return None
    def extend_or_finish():
        # For an uncertain interior valley either side can constrain the curvature.
        for direction in ((side,-side) if bracketed else (side,)):
            probe=extension(direction)
            if probe:return probe
        return best_measured_command(points),'measured optimum'

    if len(points)>=7 or not bracketed:
        if bracketed and fit['curvature_resolved'] and ci is not None and min(x)<=ci[0]<=ci[1]<=max(x):
            return None
        return extend_or_finish()
    lo=min(requested);hi=max(requested)
    candidates=[float(v) for v in (best-step,best+step) if lo<=v<=hi and new_point(v)]
    if not candidates:
        ordered=np.sort(np.unique(requested))
        candidates=[float(v) for v in (ordered[:-1]+ordered[1:])/2 if new_point(v)]
    if not candidates:return extend_or_finish()
    # Rank the candidate by the predicted vertex interval after one more
    # independent sample, assuming the present quadratic and typical SEM.
    cov=fit['covariance'];coeff=fit['coefficients_size_squared']
    def score(v):
        h=np.array([v*v,v,1.]);ch=cov@h
        variance=4*np.polyval(coeff,v)*fit['typical_sem_um']**2*fit['covariance_scale']
        updated=cov-np.outer(ch,ch)/(variance+h@ch)
        interval=vertex_interval(coeff,updated,len(points)-2)
        # A finite derivative-variance criterion breaks ties for unbounded intervals.
        slope=np.array([2*best,1.,0.])
        return (interval[1]-interval[0] if interval else np.inf,float(slope@updated@slope))
    return min(candidates,key=score),'refinement'
