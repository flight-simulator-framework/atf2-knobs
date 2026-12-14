"""Native-free TBT analysis reused from simulation-agent/simagent/diagnostics/dr_measured_optics.py.
Source SHA256: 01cb07c4366f2b9fbe1b98cf99be5697685a3f4a2dcbce2562e56a678a60a95a
"""
import numpy as np
from scipy.optimize import minimize_scalar

def waveform_arrays(data):
    names=data["names"];turns=np.asarray(data["turns"])
    arrays={key:np.asarray(data[key],float) for key in ("x","y","tmit")}
    shape=(len(turns),len(names))
    if len(set(names))!=len(names) or any(v.shape!=shape for v in arrays.values()):
        raise ValueError("Invalid TBT axes or duplicate BPM names")
    if data.get("position_unit")!="mm" or len(turns)<1 or np.any(np.diff(turns)!=1):
        raise ValueError("Need consecutive turns and mm positions")
    valid=np.asarray(data["valid"],bool)
    if valid.shape!=shape:raise ValueError("Invalid TBT validity mask")
    valid = valid & np.isfinite(arrays["tmit"]) & (arrays["tmit"]>0)&np.isfinite(arrays["x"])&np.isfinite(arrays["y"])
    return arrays,valid,turns

def _line_quality(centered, good, tune, amplitude, spectrum, frequencies, noise_floor):
    """Test a common spectral line against nearby bins and two independent time windows."""
    n=len(centered)
    time=np.arange(n)
    angle=2*np.pi*tune*time
    design=np.column_stack([np.ones(n),np.cos(angle),np.sin(angle)])
    def phasor(rows):
        coef=np.linalg.lstsq(design[rows],centered[rows],rcond=None)[0]
        return coef[1]-1j*coef[2]
    first,last=map(phasor,np.array_split(time,2))
    phase_error=np.abs(np.angle(first*np.conj(last),deg=True))
    separation=np.abs(frequencies-tune)*n
    side=(separation>=5)&(separation<=20)
    background=2*np.median(spectrum[side],axis=0)/np.hanning(n).sum()
    # Do not treat roundoff or a dead channel with an empty spectrum as signal.
    floor=max(2*noise_floor/np.sqrt(n),np.finfo(float).eps)
    line_ratio=amplitude/np.maximum(background,floor)
    ratio=np.divide(abs(first),abs(last),out=np.full(len(first),np.nan),where=abs(last)>floor)
    # Use a common decay factor. Single-BPM gain cancels from this ratio.
    candidates=good & np.isfinite(ratio) & (ratio>0)
    decay=float(np.median(ratio[candidates])) if candidates.any() else np.nan
    relative=ratio/decay
    usable=candidates & (line_ratio>5) & (phase_error<10) & (abs(relative-1)<.2)
    return usable,dict(line_ratio=np.where(good,line_ratio,np.nan),
        half_phase_difference_deg=np.where(good,phase_error,np.nan),
        half_amplitude_ratio=ratio,median_half_ratio=decay,
        normalized_half_ratio=relative)


def analyze_tbt(data,*,start_turn=1,stop_turn=None,reference=None,excluded_bpms=(),check_line=False):
    """Tune/phase/amplitude fit and relative beta; absolute beta needs calibration.

reference: {'x': {'bpm': 'dr:MB1R', 'beta_m': 8.}, ...}.
This is caller-supplied nominal or independently measured calibration.
"""
    arrays,valid,turns=waveform_arrays(data)
    stop_turn=int(turns[-1]) if stop_turn is None else stop_turn
    if isinstance(start_turn,bool) or int(start_turn)!=start_turn or start_turn not in turns:
        raise ValueError("Start turn outside waveform")
    if isinstance(stop_turn,bool) or int(stop_turn)!=stop_turn or stop_turn not in turns:
        raise ValueError("Stop turn outside waveform")
    select=(turns>=start_turn)&(turns<=stop_turn);n=int(select.sum())
    if n<16:raise ValueError("At least 16 turns required for tune analysis")
    good=np.all(valid[select],axis=0) & ~np.isin(data["names"],excluded_bpms)
    time=np.arange(n);result=dict(names=data["names"],planes={},excluded_bpms=list(excluded_bpms),
        method="Hann spectral peak + sinusoidal least-squares fit; amplitude beta",
        equilibrium_validated=False,normalization="relative beta unless external reference supplied",
        tune_convention="fractional real-waveform alias in [0.02,0.48]; integer tune unavailable",
        phase_reference_turn=int(turns[select][0]),analysis_turn_window=[int(start_turn),int(stop_turn)])
    if check_line and n>=64:
        result['method']='Hann peak + sine fit; local spectrum and split-window consistency'
    for axis in ("x","y"):
        values=arrays[axis][select].copy();values[:,~good]=0.
        centered=values-values.mean(axis=0)
        spectrum=abs(np.fft.rfft(centered*np.hanning(n)[:,None],axis=0))
        power=np.sum(spectrum**2,axis=1)
        frequencies=np.fft.rfftfreq(n);search=(frequencies>=.02)&(frequencies<=.48)
        if not good.any() or power[search].max()<=0:
            reason = ("No enabled BPM is valid throughout the fit window." if not good.any()
                      else "No oscillation power in the tune search band (0.02–0.48).")
            result["planes"][axis]=dict(valid=False,reason=reason);continue
        frequency=frequencies[np.flatnonzero(search)[np.argmax(power[search])]]
        def fit(f):
            design=np.column_stack([np.ones(n),np.cos(2*np.pi*f*time),np.sin(2*np.pi*f*time)])
            coef=np.linalg.lstsq(design,values,rcond=None)[0]
            residual=values-design@coef
            return coef,residual
        optimized=minimize_scalar(lambda f:float(np.sum(fit(f)[1][:,good]**2)),
            bounds=(max(.02,frequency-1/n),min(.48,frequency+1/n)),method="bounded",
            options={"xatol":1e-10})
        coef,residual=fit(optimized.x)
        amplitude=np.hypot(coef[1],coef[2])
        noise=np.maximum(np.std(residual,axis=0),float(data.get("bpm_noise_rms_mm",0.)))
        usable=good&(amplitude>5*noise)&np.isfinite(amplitude)
        quality=None
        if check_line and n>=64:
            usable,quality=_line_quality(centered,good,optimized.x,amplitude,spectrum,frequencies,
                                         float(data.get("bpm_noise_rms_mm",0.)))
        amp=np.where(usable,amplitude,np.nan)
        plane=dict(valid=bool(usable.any()),valid_bpms=usable,tune=float(optimized.x),
            amplitude_mm=amp,phase_rad=np.where(usable,np.arctan2(-coef[2],coef[1]),np.nan),
            residual_rms_mm=np.where(good,np.std(residual,axis=0),np.nan),
            relative_beta=amp**2/np.mean(amplitude[usable]**2) if usable.any() else amp,
            beta_m=None)
        if quality is not None:
            plane['line_quality']=quality
        if not plane["valid"] and quality is not None:
            plane['reason']=(f'0/{good.sum()} BPMs pass line/background > 5, half-phase difference < 10° '
                             'and normalized amplitude ratio within 20%.')
        elif not plane["valid"]:
            best = np.max(np.divide(amplitude[good], noise[good], out=np.zeros_like(amplitude[good]),
                                    where=noise[good] > 0))
            plane["reason"] = (f"0/{good.sum()} BPMs pass amplitude/noise > 5. "
                               f"Best {best:.2f} at fitted tune {optimized.x:.5f}.")
        if reference and axis in reference:
            ref=reference[axis];index=data["names"].index(ref["bpm"]);beta=float(ref["beta_m"])
            if not usable[index] or not np.isfinite(beta) or beta<=0:
                raise ValueError("Invalid beta reference or unmeasurable reference BPM")
            plane["beta_m"]=beta*(amp/amplitude[index])**2
            plane["calibration"]=dict(ref,source="caller-supplied; not fitted plant truth")
        result["planes"][axis]=plane
    if check_line and n>=64:
        planes=list(result['planes'].values())
        if all(p.get('valid') for p in planes) and abs(planes[0]['tune']-planes[1]['tune'])<1/n:
            # An unexcited shot can have a very reproducible common line in X and Y.
            # Do not interpret one unresolved peak as two independent beta measurements.
            for plane in planes:
                plane.update(valid=False,reason=f"X/Y peaks overlap within one FFT bin at {plane['tune']:.6f}. "
                             "Check excitation and first turn.",beta_m=None)
                plane['valid_bpms'][:]=False
                plane.pop('calibration',None)
                for key in ('phase_rad','amplitude_mm','relative_beta'):
                    plane[key][:]=np.nan
    return result
