"""Timestamp-qualified DR charge checks for Q modulation and skew diagnostics."""
import math
import time

from Knobs.DRCorrection.core import Cancelled
from . import power_pause

ICT = 'BIM:DR:nparticles'
BAD_UPDATES = 3
RECOVERY_SECONDS = 5.


class DRICTTrip(RuntimeError):
    def __init__(self, reason, minimum, *, low_sample=None):
        super().__init__(reason)
        self.minimum = minimum
        self.low_sample = low_sample


class DRICT:
    def __init__(self, backend, cancel):
        self.read = getattr(backend, 'raw_metadata', None) or backend.metadata
        self.cancel = cancel
        self.timeout = float(backend.profile.get('update_timeout_s', 15.))
        self.last_stamp = -math.inf

    def sample(self):
        if self.cancel.is_set():
            raise Cancelled('DR ICT measurement cancelled.')
        try:
            record = self.read(ICT)
            stamp = float(record['timestamp'])
        except Cancelled:
            raise
        except (OSError, RuntimeError, ValueError, TypeError, KeyError):
            return None, None
        if not math.isfinite(stamp):
            return None, None
        try:
            value = float(record['value'])
            valid = record.get('severity', 0) < 2 and math.isfinite(value)
        except (ValueError, TypeError, KeyError):
            return stamp, None
        return stamp, value if valid else None

    def good(self, minimum=0., *, fresh=True):
        """Await a good update at this setting; a repeated timestamp is one reading."""
        bad = 0
        if fresh:
            power_pause.checkpoint()
            stamp, value = self.sample()
            if stamp is not None and stamp > self.last_stamp:
                self.last_stamp = stamp
                if value is None or value <= 0 or value < minimum:
                    bad = 1
        deadline = time.monotonic() + self.timeout
        while True:
            power_pause.checkpoint()
            stamp, value = self.sample()
            if stamp is not None and stamp > self.last_stamp:
                self.last_stamp = stamp
                deadline = time.monotonic() + self.timeout
                sample = dict(timestamp=stamp, value=value)
                if value is not None and value > 0 and value >= minimum:
                    if bad:
                        sample['preceding_bad_updates'] = bad
                    return sample
                bad += 1
                if bad >= BAD_UPDATES:
                    low = sample if value is not None and value > 0 else None
                    raise DRICTTrip('Invalid DR ICT: 3 consecutive bad updates; ICT did not recover'
                                    f' (last {value}, minimum {minimum:g}).', minimum, low_sample=low)
                continue
            if time.monotonic() >= deadline:
                raise DRICTTrip(f'No fresh DR ICT update for {self.timeout:g} s.', minimum)
            self.cancel.wait(.02)

    def recovery_check(self, minimum):
        """Return a worker-side poll function. Only advancing healthy samples can release a pause."""
        healthy_since = None
        last_update = None
        def recovered():
            nonlocal healthy_since, last_update
            stamp, value = self.sample()
            now = time.monotonic()
            if last_update is None or now - last_update >= min(self.timeout, RECOVERY_SECONDS):
                healthy_since = None
            healthy = value is not None and value > 0 and value >= minimum
            if stamp is None or stamp < self.last_stamp or not healthy:
                healthy_since = None
            if stamp is None or stamp <= self.last_stamp:
                return False
            self.last_stamp = stamp
            last_update = now
            if not healthy:
                return False
            if healthy_since is None:
                healthy_since = now
            return now - healthy_since >= RECOVERY_SECONDS
        return recovered
