"""Tx Test: finds transmissions in the spectrum and reports peak, width, SNR and duration."""

import time
from collections import deque

import numpy as np


# Tx Test: a transmission is a block of spectrum this far above the background reference
TX_THRESHOLD_DB = 6.0           # on the TX_STAT_KHZ-average excess above band median, central 50%

TX_MAX_BW_KHZ = 25.0            # wider than this above threshold is not a voice transmission

TX_STAT_KHZ = 2.0               # detection statistic: power averaged over this width

TX_MIN_S = 1.5                  # continuous time above threshold needed to confirm a transmission

TX_GAP_S = 0.3                  # a dropout shorter than this does not end a transmission

TX_SKIP_S = 0.5                 # left out of the peak-hold trace at the start and at the end

TX_MAX_S = 60.0                 # longer than this is taken as a constant carrier, not a transmission

TX_CHANNEL_HALF_KHZ = 7.5       # the transmission's channel: within this of its strongest column

TX_REF_TAU_S = 60.0             # background reference follows slow changes while nothing is detected

TX_WARMUP_S = 5.0               # initial background reference = average over this long

TX_SMOOTH_KHZ = 1.0             # bandwidth is measured on the average spectrum, smoothed over this

TX_BW_DB = 6.0                  # occupied bandwidth: contiguous columns within this of the peak

TX_DELAY_S = TX_GAP_S + TX_SKIP_S   # rows are held this long, so the last TX_SKIP_S can be dropped


def tx_line(r, raw):
    """One log line for a finished transmission."""
    unit = "dB (raw)" if raw else "dB SNR"
    stamp = time.strftime("%H:%M:%S", time.gmtime(r["wall"]))
    bw = "--" if r["bw"] is None else f"{r['bw']:.1f} kHz"
    pk = "--" if r["peak"] is None else f"{r['peak']:+.1f} {unit}"
    av = "--" if r["avg"] is None else f"{r['avg']:+.1f} {unit}"
    sn = "--" if r.get("snr") is None else f"{r['snr']:+.1f} dB"
    return (f"{stamp} UTC  {r['mhz']:.4f} MHz  BW {bw}  peak {pk}  avg {av}  "
            f"avg SNR {sn}  {r['dur']:.1f} s")


def tx_noise_line(rep):
    """One log line of background noise stats."""
    stamp = time.strftime("%H:%M", time.gmtime(rep["wall"]))
    return (f"{stamp} UTC  NOISE  floor {rep['floor']:.1f} dB (raw, central 50%)  "
            f"2 kHz-avg excess above median, max {rep['max']:+.1f} dB, mean {rep['mean']:+.2f} dB, "
            f"threshold {TX_THRESHOLD_DB:.1f} dB  over {rep['rows']} rows")


class TxDetector:
    """Tx Test: finds transmissions and their peak, bandwidth, SNR and duration, and tracks the
    background. Peak hold uses the rows feed() returns."""

    def __init__(self, freq_khz, row_s):
        self.freq_khz = freq_khz
        self.row_s = row_s
        n = len(freq_khz)
        dk = float(np.median(np.diff(freq_khz)))
        self.n_stat = max(1, int(round(TX_STAT_KHZ / dk)))
        idx = np.arange(n)
        self.center_mask = (idx >= n // 4) & (idx < 3 * n // 4)
        self.ref_lin = None     # background reference, linear power per column
        self.ref_s = None       # ref_lin averaged over TX_STAT_KHZ
        self.warm_sum = None
        self.warm_n = 0
        self.new_result = None  # finished transmission waiting to be logged
        self._reset_noise()
        self.reset_events()

    def _smooth(self, arr, n):
        n = min(n, len(arr))         # np.convolve 'same' returns the longer input's length
        return np.convolve(arr, np.ones(n) / n, mode="same")

    def _reset_noise(self):
        self.noise_max = -np.inf
        self.noise_sum = 0.0
        self.noise_n = 0

    def _noise_sample(self, top, mean):
        self.noise_max = max(self.noise_max, top)
        self.noise_sum += mean
        self.noise_n += 1

    def take_noise_report(self, reset=True):
        """Noise stats since the last reset, or None if there is nothing to report.
        reset=False reads them without clearing the accumulators (for Check Noise)."""
        if self.ref_lin is None or self.noise_n == 0:
            if reset:
                self._reset_noise()
            return None
        rep = {"wall": time.time(),
               "floor": float(np.median(10 * np.log10(self.ref_lin[self.center_mask] + 1e-30))),
               "max": float(self.noise_max),
               "mean": self.noise_sum / self.noise_n,
               "rows": self.noise_n}
        if reset:
            self._reset_noise()
        return rep

    def reset_events(self):
        """Forget any candidate or transmission in progress (keeps the background reference)."""
        self._drop_candidate()
        self.new_result = None

    def reset_reference(self):
        """Discard the background reference and re-measure it from the next warm-up period."""
        self._drop_candidate()
        self.ref_lin = None
        self.ref_s = None
        self.warm_sum = None
        self.warm_n = 0

    def _drop_candidate(self):
        self.cand = None        # row time at which the current candidate began
        self.last_above = None  # row time of the latest row above threshold
        self.center = None      # column of the signal's strongest statistic
        self.mask = None        # columns within the channel
        self.active = False     # True once the candidate has lasted TX_MIN_S
        self.queue = deque()    # (t, display row, linear row, channel peak), held back
        self.tx_start = None
        self.tx_peak = None
        self.tx_sum = 0.0
        self.tx_n = 0
        self.tx_abs = None      # per-column sum of linear power over the counted rows
        self.tx_lin = None      # per-column sum of power relative to the peak's level
        self.last = None

    def _width_khz(self, S):
        """Width of the contiguous columns around the candidate centre at or above threshold."""
        lo = hi = self.center
        while lo > 0 and S[lo - 1] >= TX_THRESHOLD_DB:
            lo -= 1
        while hi < len(S) - 1 and S[hi + 1] >= TX_THRESHOLD_DB:
            hi += 1
        return float(self.freq_khz[hi] - self.freq_khz[lo])

    def _track_ref(self, lin):
        w = self.row_s / TX_REF_TAU_S
        self.ref_lin = self.ref_lin + w * (lin - self.ref_lin)
        self.ref_s = self._smooth(self.ref_lin, self.n_stat)

    def feed(self, t, lin, disp):
        """One row at time t (s since configure). lin: averaged linear power per column;
        disp: displayed values. Returns the display rows to count toward peak hold now."""
        if self.ref_lin is None:
            self.warm_sum = lin.copy() if self.warm_sum is None else self.warm_sum + lin
            self.warm_n += 1
            if t >= TX_WARMUP_S:
                self.ref_lin = self.warm_sum / self.warm_n
                self.ref_s = self._smooth(self.ref_lin, self.n_stat)
            return [disp]
        S = 10 * np.log10(self._smooth(lin, self.n_stat) / self.ref_s + 1e-30)
        S = S - float(np.median(S[self.center_mask]))     # remove band-wide floor changes
        if self.cand is None:
            masked = np.where(self.center_mask, S, -np.inf)
            idx = int(np.argmax(masked))
            top = float(masked[idx])
            if top < TX_THRESHOLD_DB:
                self._noise_sample(top, float(S[self.center_mask].mean()))
                self._track_ref(lin)
                return [disp]
            self.cand = t
            self.center = idx
            self.mask = np.abs(self.freq_khz - self.freq_khz[idx]) <= TX_CHANNEL_HALF_KHZ
            self.last_above = t
            self.queue.clear()
        if float(S[self.mask].max()) >= TX_THRESHOLD_DB:
            self.last_above = t
        out = []
        if t - self.last_above > TX_GAP_S or t - self.cand > TX_MAX_S:
            if self.active:
                self._finish()          # the queue holds only the last TX_SKIP_S: dropped
            else:
                out.extend(d for _, d, _, _ in self.queue)     # not a transmission after all
            self._drop_candidate()
            out.append(disp)
            return out
        if t >= self.cand + TX_SKIP_S:
            self.queue.append((t, disp, lin, float(disp[self.mask].max())))
        if not self.active and self.last_above - self.cand >= TX_MIN_S:
            if self._width_khz(S) > TX_MAX_BW_KHZ:
                out.extend(d for _, d, _, _ in self.queue)     # too wide: not voice
                self._drop_candidate()
                out.append(disp)
                return out
            self.active = True
            self.tx_start = time.time() - (t - self.cand)
        if self.active:
            while self.queue and self.queue[0][0] <= t - TX_DELAY_S:
                _, d, l, pk = self.queue.popleft()
                out.append(d)
                self._count(l, d, pk)
        return out

    def _count(self, lin, disp, pk):
        self.tx_peak = pk if self.tx_peak is None else max(self.tx_peak, pk)
        self.tx_sum += pk
        self.tx_n += 1
        self.tx_abs = lin.copy() if self.tx_abs is None else self.tx_abs + lin
        rel = 10 ** (disp / 10.0)
        self.tx_lin = rel.copy() if self.tx_lin is None else self.tx_lin + rel

    def _bandwidth(self):
        """Width in kHz of the contiguous columns within TX_BW_DB of the peak, the peak column,
        and the first and last of those columns."""
        if self.tx_lin is None:
            return None, self.center, None, None
        mean = self.tx_lin / self.tx_n
        dk = float(np.median(np.diff(self.freq_khz)))
        n = max(1, min(int(round(TX_SMOOTH_KHZ / dk)), len(mean)))
        spec = 10 * np.log10(np.convolve(mean, np.ones(n) / n, mode="same") + 1e-30)
        p = int(np.argmax(np.where(self.mask, spec, -np.inf)))
        level = spec[p] - TX_BW_DB
        lo = p
        while lo > 0 and spec[lo - 1] >= level:
            lo -= 1
        hi = p
        while hi < len(spec) - 1 and spec[hi + 1] >= level:
            hi += 1
        return float(self.freq_khz[hi] - self.freq_khz[lo]), p, lo, hi

    def _finish(self):
        bw, p, lo, hi = self._bandwidth()
        snr = None
        if lo is not None and self.tx_abs is not None:
            sig = float(np.mean(self.tx_abs[lo:hi + 1] / self.tx_n))
            bg = float(np.mean(self.ref_lin[lo:hi + 1]))
            snr = 10 * np.log10(sig / bg + 1e-30)
        self.last = {"wall": self.tx_start,
                     "mhz": float(self.freq_khz[p]) / 1e3,
                     "bw": bw,
                     "peak": self.tx_peak,
                     "avg": self.tx_sum / self.tx_n if self.tx_n else None,
                     "snr": snr,
                     "dur": self.last_above - self.cand}
        self.new_result = self.last
