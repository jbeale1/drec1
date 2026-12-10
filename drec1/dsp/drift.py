"""Drift mode: frequency of one dominant carrier against time, and its drift rate in Hz per minute.

The 15 s averaged spectrum decides whether one peak stands DRIFT_MARGIN_DB above everything else in the
displayed span. While it does, the IQ samples are mixed down at the peak, low-pass filtered and decimated
to DRIFT_FS_HZ, and the carrier's frequency is measured once a second from the slope of its phase. That is
far finer than the FFT bins. The drift rate is a straight-line fit to the last DRIFT_FIT_S seconds of those
measurements."""

import math
from collections import deque

import numpy as np
from scipy import signal as ssig


DRIFT_MARGIN_DB = 10.0          # the peak must stand this far above every other signal in the 15 s average

DRIFT_SKIRT_DB = 3.0            # the peak's own skirt reaches out until the average falls this close to the floor

DRIFT_GUARD_BINS = 3            # and this many columns more on each side

DRIFT_FS1_HZ = 2000.0           # first decimation stage, about this rate

DRIFT_FS_HZ = 100.0             # final rate of the mixed-down carrier

DRIFT_CUT1_HZ = 300.0           # first-stage low-pass cutoff

DRIFT_CUT_HZ = 30.0             # final low-pass cutoff: the carrier is kept within this of the mixer

DRIFT_RECENTRE_HZ = 8.0         # the mixer moves to the carrier when it has wandered this far

DRIFT_LOST_HZ = 25.0            # a measurement this far from the 15 s average's peak restarts the mixer there

DRIFT_BLOCK_S = 1.0             # one frequency measurement per block

DRIFT_FIT_S = 60.0              # drift rate: fit over this many seconds of measurements

DRIFT_MIN_FIT_S = 20.0          # no rate until the measurements cover this long

DRIFT_KEEP_S = 3600.0           # measurements kept for the plot

DRIFT_CSV_FIELDS = ["utc", "epoch", "freq_hz", "rate_hz_per_min", "margin_db", "carrier_dbfs", "snr_db"]


def _skirt(db, i):
    """Columns lo..hi (inclusive) taken by the peak at column i: out to where the trace falls within
    DRIFT_SKIRT_DB of the median floor, plus DRIFT_GUARD_BINS on each side."""
    n = len(db)
    edge = float(np.median(db)) + DRIFT_SKIRT_DB
    lo = i
    while lo > 0 and db[lo - 1] > edge:
        lo -= 1
    hi = i
    while hi < n - 1 and db[hi + 1] > edge:
        hi += 1
    return max(0, lo - DRIFT_GUARD_BINS), min(n - 1, hi + DRIFT_GUARD_BINS)


def carrier_snr_db(lin_power):
    """Power in the strongest peak's columns (its skirt) over the power in every other displayed column,
    dB, from the averaged spectrum. None with no data or nothing outside the peak."""
    if lin_power is None or len(lin_power) < 8:
        return None
    p = np.asarray(lin_power, dtype=np.float64)
    db = 10.0 * np.log10(p + 1e-20)
    lo, hi = _skirt(db, int(np.argmax(db)))
    carrier = float(np.sum(p[lo:hi + 1]))
    other = float(np.sum(p)) - carrier
    if other <= 0.0:
        return None
    return 10.0 * math.log10(max(carrier, 1e-30) / other)


def dominant_peak(freq_khz, lin_power):
    """Peak of the averaged spectrum (linear power per displayed column) and how far, in dB, it stands
    above the highest point outside its own skirt. Returns (freq_hz, margin_db), or None with no data.
    The frequency is interpolated on the dB values (Gaussian fit), to a fraction of a column."""
    if freq_khz is None or lin_power is None or len(lin_power) < 8:
        return None
    db = 10.0 * np.log10(np.asarray(lin_power, dtype=np.float64) + 1e-20)
    n = len(db)
    i = int(np.argmax(db))
    floor = float(np.median(db))
    lo, hi = _skirt(db, i)
    rest = np.concatenate((db[:lo], db[hi + 1:]))
    second = float(np.max(rest)) if rest.size else floor
    f = float(freq_khz[i])
    if 0 < i < n - 1:
        a, b, c = db[i - 1], db[i], db[i + 1]
        den = a - 2.0 * b + c
        if den < 0.0:
            d = min(0.5, max(-0.5, 0.5 * (a - c) / den))
            f += d * float(freq_khz[i + 1] - freq_khz[i - 1]) / 2.0
    return f * 1e3, float(db[i]) - second


class _Decimator:
    """Low-pass FIR and keep every d-th sample, with the filter state carried across calls."""

    def __init__(self, fs, d, cutoff):
        self.d = d
        taps = int(4.0 * fs / max(fs / d - 2.0 * cutoff, 1.0)) | 1
        self.h = ssig.firwin(taps, cutoff, fs=fs, window=("kaiser", 7.0)).astype(np.float64)
        self.pre = -(-(taps - 1) // d) * d          # history kept: whole output periods, at least taps - 1
        self.hist = np.zeros(self.pre, dtype=np.complex128)
        self.delay = (taps - 1) / 2.0               # group delay, input samples

    def run(self, x):
        """x: a whole number of output periods. Returns len(x) // d outputs."""
        ext = np.concatenate((self.hist, x))
        self.hist = ext[-self.pre:]
        y = ssig.upfirdn(self.h, ext, 1, self.d)
        k0 = self.pre // self.d
        return y[k0:k0 + len(x) // self.d]


class DriftTracker:
    """Measures the dominant carrier once a second while it stays dominant. Frequencies are absolute (Hz)."""

    def __init__(self, ring, rate):
        self.ring = ring
        self.rate = float(rate)
        self.d1 = max(1, int(round(self.rate / DRIFT_FS1_HZ)))
        self.fs1 = self.rate / self.d1
        self.d2 = max(1, int(round(self.fs1 / DRIFT_FS_HZ)))
        self.fs = self.fs1 / self.d2
        self.nblk = max(10, int(round(DRIFT_BLOCK_S * self.fs)))       # outputs per measurement
        self.points = deque()           # (epoch, freq_hz)
        self.margin_db = None           # latest dominance margin, dB
        self.state = "waiting"          # "waiting" (no dominant peak) or "tracking"
        self.tune_hz = None
        self._reset()

    def _reset(self):
        self.pos = None                 # next ring sample to read
        self.nco_hz = None              # mixer frequency, offset from tuning
        self.phase = 0.0                # mixer phase, cycles
        self.st1 = _Decimator(self.rate, self.d1, DRIFT_CUT1_HZ)
        self.st2 = _Decimator(self.fs1, self.d2, DRIFT_CUT_HZ)
        self.buf = np.zeros(0, dtype=np.complex128)     # decimated samples not yet measured
        self.buf_start = 0              # ring sample of buf[0], before filter delay
        self.skip = 1                   # blocks still to discard after a (re)start or recentre

    def clear(self):
        self.points.clear()

    def process(self, tune_hz, peak):
        """peak: dominant_peak() of the 15 s average, or None. Returns the new measurements as
        (epoch, freq_hz, carrier_dbfs): the carrier's power is the mean power in the +-DRIFT_CUT_HZ channel
        over the 1 s block, relative to a full-scale sample (0 dBFS)."""
        if tune_hz != self.tune_hz:
            self.tune_hz = tune_hz
            self._reset()
        self.margin_db = None if peak is None else peak[1]
        if peak is None or peak[1] < DRIFT_MARGIN_DB:
            self.state = "waiting"
            if self.nco_hz is not None:
                self._reset()           # tracking pauses; it starts afresh when the peak is dominant again
            return []
        f_avg = peak[0]
        self.state = "tracking"
        if self.nco_hz is None:
            self.nco_hz = f_avg - tune_hz
        ring = self.ring
        per = self.d1 * self.d2
        if self.pos is None or ring.total - self.pos > ring.size // 2:
            self.pos = ring.total - (ring.total % per)
            self.buf = np.zeros(0, dtype=np.complex128)
            self.buf_start = self.pos
        avail = ring.total - self.pos
        n = (avail // per) * per
        if n <= 0:
            return []
        x = ring.read(self.pos, n)
        if x is None:
            self._reset()
            return []
        k = np.arange(n, dtype=np.float64)
        cyc = self.phase + self.nco_hz * k / self.rate
        self.phase = float((self.phase + self.nco_hz * n / self.rate) % 1.0)
        mixed = x.astype(np.complex128) * np.exp(-2j * np.pi * (cyc % 1.0))
        y = self.st2.run(self.st1.run(mixed))
        if self.buf.size == 0:
            self.buf_start = self.pos
        self.buf = np.concatenate((self.buf, y))
        self.pos += n
        out = []
        while self.buf.size >= self.nblk:
            blk, self.buf = self.buf[:self.nblk], self.buf[self.nblk:]
            first = self.buf_start
            self.buf_start += self.nblk * per
            if self.skip > 0:           # filters still settling
                self.skip -= 1
                continue
            ph = np.unwrap(np.angle(blk))
            t = np.arange(self.nblk) / self.fs
            slope = np.polyfit(t - t.mean(), ph, 1)[0]
            df = slope / (2.0 * math.pi)
            f_off = self.nco_hz + df
            if abs(f_off - (f_avg - tune_hz)) > DRIFT_LOST_HZ:
                self.nco_hz = f_avg - tune_hz           # locked onto something else: start again at the peak
                self.skip = 1
                self.buf = self.buf[:0]                 # the rest was mixed at the old frequency
                break
            # centre of the block, less the filters' delay, in ring samples
            centre = first + (self.nblk * per) / 2.0 - self.st1.delay - self.st2.delay * self.d1
            wall = ring.wall_at(int(centre), self.rate)
            if wall is None:
                continue
            f_hz = tune_hz + f_off
            pwr = float(np.mean(blk.real ** 2 + blk.imag ** 2))
            self.points.append((wall, f_hz))
            out.append((wall, f_hz, 10.0 * math.log10(pwr + 1e-30)))
            if abs(df) > DRIFT_RECENTRE_HZ:
                self.nco_hz = f_off                     # follow the carrier; the next block may see the step
                self.skip = 1
                self.buf = self.buf[:0]                 # the rest was mixed at the old frequency
                break
        while self.points and self.points[0][0] < self.points[-1][0] - DRIFT_KEEP_S:
            self.points.popleft()
        return out

    def rate_fit(self, now=None):
        """Straight-line fit to the last DRIFT_FIT_S seconds. Returns (rate_hz_per_min, freq_hz at the newest
        point, rms_hz, npts, span_s), or None while the measurements cover less than DRIFT_MIN_FIT_S."""
        if not self.points:
            return None
        t_end = self.points[-1][0] if now is None else now
        pts = [(t, f) for t, f in self.points if t >= t_end - DRIFT_FIT_S]
        if len(pts) < 3:
            return None
        t = np.array([p[0] for p in pts])
        f = np.array([p[1] for p in pts])
        span = float(t[-1] - t[0])
        if span < DRIFT_MIN_FIT_S:
            return None
        t0 = t.mean()
        f0 = f.mean()
        b, a = np.polyfit(t - t0, f - f0, 1)
        resid = (f - f0) - (a + b * (t - t0))
        rms = float(np.sqrt(np.mean(resid ** 2)))
        return b * 60.0, f0 + a + b * (t[-1] - t0), rms, len(pts), span
