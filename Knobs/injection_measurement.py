"""Fresh acquisition contract for injection tools; no EPICS or GUI imports.

Backends supply timestamped values after setting readback and settling. Distinct
IOC records are not claimed to be pulse-ID matched unless IDs are supplied.
All charges passed to capture verification must be calibrated in electrons.
"""
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import mean, stdev
import time


class AcquisitionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Record:
    values: dict
    timestamps: dict
    settings_id: str
    valid: bool = True
    pulse_ids: dict | None = None


@dataclass(frozen=True)
class Batch:
    records: tuple
    attempted_reads: int
    rejected_records: int
    settings_id: str
    barrier: dict
    turn: int | None = None
    capture_calibrated: bool = False
    charge_unit: str = 'unqualified'

    def mean(self, name):
        return mean(r.values[name] for r in self.records)

    def sem(self, name):
        return stdev(r.values[name] for r in self.records)/sqrt(len(self.records)) if len(self.records)>1 else None

    @property
    def pulse_matched(self):
        return bool(self.records) and all(r.pulse_ids is not None
            and set(r.pulse_ids)==set(r.values) and None not in r.pulse_ids.values()
            and len(set(r.pulse_ids.values()))==1 for r in self.records)


def collect(read, *, barrier, settings_id, count=10, timeout=15., max_attempts=1000,
            cancelled=lambda: False, clock=time.monotonic, idle=lambda: time.sleep(.01),
            event=lambda **kw: None, turn=None, capture_calibrated=False,
            charge_unit='unqualified', positive=(), nonnegative=()):
    """Read nonoverlapping records after the supplied post-settle barrier.

    Zero downstream charge is valid loss; missing or invalid data is separate.
    A denominator floor is a calibrated backend decision, not hidden clipping.
    event is called for EVERY attempt so a session can account retries/budget.
    """
    if type(count) is not int or count<1 or type(max_attempts) is not int or max_attempts<count:
        raise ValueError('Positive sample count and sufficient attempt budget required')
    if not barrier or not settings_id or not isfinite(timeout) or timeout<=0:
        raise ValueError('Post-settle barrier, settings ID and finite timeout required')
    if not all(isfinite(v) for v in barrier.values()):raise ValueError('Invalid barrier')
    channels=set(barrier)
    if not set(positive).union(nonnegative)<=channels:raise ValueError('Unknown validity channel')
    stamps=dict(barrier); samples=[]; rejected=0; deadline=clock()+timeout
    seen_pulses=set()
    for attempt in range(1,max_attempts+1):
        if cancelled():raise InterruptedError('Acquisition cancelled')
        if clock()>=deadline:raise TimeoutError('Fresh acquisition timed out')
        event(kind='read_attempt',attempt=attempt)
        record=read()
        if cancelled():raise InterruptedError('Acquisition cancelled')
        if clock()>=deadline:raise TimeoutError('Read exceeded acquisition deadline')
        if record.settings_id!=settings_id:raise AcquisitionError('Settings changed during acquisition')
        if set(record.values)!=channels or set(record.timestamps)!=channels:
            raise AcquisitionError('Diagnostic channel set changed')
        if not all(isfinite(v) for v in record.timestamps.values()):
            raise AcquisitionError('Missing finite IOC timestamps')
        fresh=all(record.timestamps[k]>stamps[k] for k in channels)
        if fresh:
            stamps=dict(record.timestamps)
            valid=record.valid and all(isfinite(v) for v in record.values.values())
            valid=valid and all(record.values[k]>0 for k in positive)
            valid=valid and all(record.values[k]>=0 for k in nonnegative)
            if record.pulse_ids is not None:
                if set(record.pulse_ids)!=channels or None in record.pulse_ids.values():valid=False
                elif len(set(record.pulse_ids.values()))!=1:valid=False
                else:
                    pulse=next(iter(record.pulse_ids.values()))
                    if pulse in seen_pulses:valid=False
                    seen_pulses.add(pulse)
            if valid:
                # Copy mutable dictionaries owned by the I/O client.
                samples.append(Record(dict(record.values),dict(record.timestamps),settings_id,
                                      True,None if record.pulse_ids is None else dict(record.pulse_ids)))
            else:rejected+=1
            event(kind='sample',accepted=valid,collected=len(samples),rejected=rejected)
            if len(samples)==count:
                return Batch(tuple(samples),attempt,rejected,settings_id,dict(barrier),
                             turn,capture_calibrated,charge_unit)
        idle()
    raise TimeoutError('Acquisition attempt budget exhausted')


def capture_confirmation(batches, *, initial_l0, threshold=.8, min_samples=10):
    """Point-estimate engineering check; not a confidence-level guarantee.

    Requires two new 300-turn, calibrated, held-setting batches. Deliberately
    does not accept a turn-300 / turn-1 BPM intensity ratio as DR/L0 charge.
    """
    if not isfinite(initial_l0) or initial_l0<=0:raise ValueError('Fixed initial L0 required')
    if not isfinite(threshold) or not 0<threshold<=1 or type(min_samples) is not int or min_samples<1:
        raise ValueError('Invalid verification criterion')
    if len(batches)!=2:return False
    previous=None; settings=None; seen_pulses=set()
    for batch in batches:
        if (batch.turn!=300 or not batch.capture_calibrated or batch.charge_unit!='electrons'
                or len(batch.records)<min_samples):return False
        if not batch.settings_id or any(k not in batch.barrier or not isfinite(batch.barrier[k])
                                       for k in ('L0','BTE','DR')):return False
        if settings is None:settings=batch.settings_id
        if batch.settings_id!=settings:return False
        stamps=batch.barrier.copy()
        for record in batch.records:
            if record.settings_id!=settings or not record.valid:return False
            required=('L0','BTE','DR')
            if any(k not in record.values or k not in record.timestamps or k not in stamps for k in required):return False
            if any(not isfinite(record.values[k]) or record.values[k]<0 for k in required):return False
            if record.values['L0']<=0:return False
            if any(not isfinite(record.timestamps[k]) or record.timestamps[k]<=stamps[k] for k in required):return False
            if previous is not None and any(record.timestamps[k]<=previous[k] for k in required):return False
            if record.pulse_ids is not None:
                if any(k not in record.pulse_ids for k in required):return False
                ids={record.pulse_ids[k] for k in required}
                if None in ids or len(ids)!=1:return False
                pulse=next(iter(ids))
                if pulse in seen_pulses:return False
                seen_pulses.add(pulse)
            stamps=record.timestamps.copy();previous=stamps
        l0=batch.mean('L0');bte=batch.mean('BTE');dr=batch.mean('DR')
        if min(bte/l0,dr/l0,dr/initial_l0)<threshold:return False
    return True
