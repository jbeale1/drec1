"""Spur map: a sweep of the receiver across 144-148 MHz that records the receiver's own spurs, and the
helpers that let the live spectrum subtract them.

The map is made with the same window and FFT size as the live display (SPUR_NFFT). It is stored on a grid
SPUR_OVER times finer than the FFT bins, from zero-padded transforms of the same frames, so its values are on
the live display's power scale and a live bin can be looked up at its own centre frequency."""

import json
import math
import os
import warnings

import numpy as np

SPUR_FILE = "spur_map.npz"
SPUR_LOG = "spur_sweep_log.txt"         # per-window diagnostics of the last sweep
SPUR_NFFT = 65536                       # FFT size of the sweep and of the display while a map is applied
SPUR_OVER = 8                           # map grid is this many times finer than the FFT bins
SPUR_LINE_HZ = 145_920_000              # the internal line, reported in the sweep log
SPUR_BAND_LO_HZ = 144_000_000
SPUR_BAND_HI_HZ = 148_000_000
SPUR_SETTLE_S = 0.5                     # samples after a retune are discarded
SPUR_DWELL_S = 3.0                      # samples averaged per window
SPUR_THRESH_DB = 6.0                    # a grid point this far above its block median is a spur
SPUR_FLOOR_BLOCK_HZ = 1000.0            # block size for the median floor
USABLE = 0.4                            # fraction of the receiver rate, each side of a centre, that is used
MAX_CHUNK_FRAMES = 4                    # frames transformed per call, to bound memory


def sweep_centres(rate):
    """Window centres (integer Hz) whose usable parts tile 144-148 MHz."""
    step = 0.8 * rate
    n = int(math.ceil((SPUR_BAND_HI_HZ - SPUR_BAND_LO_HZ) / step))
    first = SPUR_BAND_LO_HZ + USABLE * rate
    return [int(round(first + i * step)) for i in range(n)]


def map_df(rate):
    """Spacing of the stored map grid, Hz."""
    return rate / (SPUR_NFFT * SPUR_OVER)


def spur_sub_values(lines, lo_hz, df, rate, nfft, tune_hz, kk):
    """Map power to subtract from bins kk (indices into an fftshift-ed FFT of length nfft) of a window tuned to
    tune_hz: four-point cubic interpolation between map points, which follows the window's main lobe closely
    enough to remove a spur. Bins with no map points around them get zero."""
    n = len(lines)
    ratio = (rate / nfft) / df
    x = (tune_hz - lo_hz) / df + (kk - nfft // 2) * ratio
    i0 = np.floor(x).astype(np.int64)
    t = (x - i0).astype(np.float32)
    ok = (i0 >= 1) & (i0 + 2 < n)

    def pt(o):
        return lines[np.clip(i0 + o, 0, n - 1)]

    val = (-t * (t - 1) * (t - 2) / 6.0 * pt(-1)
           + (t + 1) * (t - 1) * (t - 2) / 2.0 * pt(0)
           - (t + 1) * t * (t - 2) / 2.0 * pt(1)
           + (t + 1) * t * (t - 1) / 6.0 * pt(2))
    out = np.zeros(len(kk), dtype=np.float32)
    out[ok] = np.maximum(val, 0.0)[ok]
    return out


class SpurSweep:
    """Steps the receiver through the sweep centres and averages each window's spectrum. process() is called
    from the GUI timer and reads only samples that have arrived since the last call."""

    def __init__(self, ring, rate, tune_fn, dwell_s=SPUR_DWELL_S, settle_s=SPUR_SETTLE_S):
        self.ring = ring
        self.rate = rate
        self.tune_fn = tune_fn
        self.hop = SPUR_NFFT // 2
        self.win = np.hanning(SPUR_NFFT).astype(np.float32)
        self.nfft = SPUR_NFFT * SPUR_OVER          # zero-padded transform: same window, finer grid
        self.half = self.nfft // 2
        self.df = map_df(rate)
        self.centres = sweep_centres(rate)
        self.m = int(round((SPUR_BAND_HI_HZ - SPUR_BAND_LO_HZ) / self.df)) + 1
        self.grid = np.full(self.m, np.nan, dtype=np.float32)
        offsets = (np.arange(self.nfft) - self.half) * self.df
        self.usable = np.nonzero(np.abs(offsets) <= USABLE * rate)[0]
        self.settle_n = int(settle_s * rate)
        self.dwell_n = int(dwell_s * rate)
        self.i = -1
        self.windows_done = 0
        self.done = False
        self.cancelled = False
        self.error = None
        self.log = []                   # one diagnostic line per finished window
        self.last_stats = (float("nan"), float("nan"))   # (sample dB, median dB) of the last finished window
        self.t0 = self.pos = self.end = 0
        self.acc = None
        self.nacc = 0
        self._next_window()

    def _next_window(self):
        self.i += 1
        if self.i >= len(self.centres):
            self.done = True
            return
        hz = self.centres[self.i]
        if not self.tune_fn(hz):
            self.error = f"tuning to {hz / 1e6:.3f} MHz failed"
            self.done = True
            return
        self.t0 = self.ring.total + self.settle_n
        self.pos = self.t0
        self.end = self.t0 + self.dwell_n
        self.acc = np.zeros(self.nfft)
        self.nacc = 0
        self.samp_pow = 0.0             # sum of |sample|^2 over the window's new samples, for the log
        self.samp_n = 0

    def process(self):
        if self.done:
            return
        total = self.ring.total
        limit = min(total, self.end)
        while limit - self.pos >= SPUR_NFFT:
            k = min((limit - self.pos - SPUR_NFFT) // self.hop + 1, MAX_CHUNK_FRAMES)
            seg = self.ring.read(self.pos, (k - 1) * self.hop + SPUR_NFFT)
            if seg is None:                       # overwritten before it was read: measure this window again
                self.i -= 1
                self._next_window()
                return
            frames = np.lib.stride_tricks.sliding_window_view(seg, SPUR_NFFT)[::self.hop]
            X = np.fft.fft(frames * self.win, n=self.nfft, axis=1)
            self.acc += (X.real * X.real + X.imag * X.imag).sum(axis=0)
            self.nacc += k
            new = seg[:k * self.hop]
            self.samp_pow += float(np.sum(new.real.astype(np.float64) ** 2 + new.imag.astype(np.float64) ** 2))
            self.samp_n += len(new)
            self.pos += k * self.hop
            limit = min(total, self.end)
        if total >= self.end and self.end - self.pos < SPUR_NFFT:
            self._finish_window()

    def _finish_window(self):
        if self.nacc == 0:
            self.error = "no data in a window"
            self.done = True
            return
        P = np.fft.fftshift(self.acc / self.nacc).astype(np.float32)
        c = self.centres[self.i]
        o = int(round((c - SPUR_BAND_LO_HZ) / self.df))
        j = o + (self.usable - self.half)
        ok = (j >= 0) & (j < self.m)
        self.grid[j[ok]] = P[self.usable[ok]]
        self.windows_done += 1
        self._log_window(c, P)
        self._next_window()

    def _log_window(self, c, P):
        """Diagnostic record of one window: sample level, the usable part's median and peak, and the level at
        SPUR_LINE_HZ when it falls inside the window."""
        def db(x):
            return 10.0 * math.log10(x) if x > 0 else float("nan")

        Pu = P[self.usable].astype(np.float64)
        pos = Pu[Pu > 0]
        samp = db(self.samp_pow / self.samp_n) if self.samp_n else float("nan")
        med = db(float(np.median(pos))) if pos.size else float("nan")
        kmax = int(self.usable[int(np.argmax(Pu))])
        pk = db(float(Pu.max()))
        fpk = c + (kmax - self.half) * self.df
        if abs(SPUR_LINE_HZ - c) <= USABLE * self.rate:
            line = db(float(P[int(round(self.half + (SPUR_LINE_HZ - c) / self.df))]))
            line_txt = f"{SPUR_LINE_HZ / 1e6:.3f} {line:.1f} dB"
        else:
            line_txt = "-"
        self.last_stats = (samp, med)
        self.log.append(f"window {self.i + 1:2d}  {c / 1e6:.4f} MHz  samples {samp:.1f} dB  median {med:.1f} dB  "
                        f"peak {pk:.1f} dB at {fpk / 1e6:.6f} MHz  nonzero {pos.size}/{Pu.size}  line {line_txt}")

    def cancel(self):
        self.cancelled = True
        self.done = True


def save_map(path, lines, meta):
    """Write the spur points (see spur_lines) and metadata. Only the points above zero are stored."""
    idx = np.nonzero(lines)[0].astype(np.int64)
    tmp = path + ".part.npz"                       # written first, then renamed: no half-written map
    np.savez_compressed(tmp, idx=idx, val=lines[idx].astype(np.float32),
                        n=np.int64(len(lines)), meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def load_map(path):
    """Return (dense spur lines, metadata)."""
    with np.load(path, allow_pickle=False) as d:
        lines = np.zeros(int(d["n"]), dtype=np.float32)
        lines[d["idx"]] = d["val"]
        return lines, json.loads(str(d["meta"]))


def spur_lines(grid, df):
    """Linear power of the map's spur points, zero elsewhere.

    Detection uses the average over one live bin's worth of map points (about 17 points, the window's main lobe),
    because a single map point of noise swings several dB and would pass a 6 dB test. A block is a spur where that
    average is SPUR_THRESH_DB above the median of its 1 kHz block. The raw map values are kept across the whole
    main lobe of each spur, and everything else is zero, so the floor itself is never subtracted.
    Unmeasured points (NaN) are zero."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    valid = np.isfinite(grid)
    g0 = np.where(valid, grid, 0.0).astype(np.float32)
    width = 2 * SPUR_OVER + 1                                         # one live bin, centred
    sm = uniform_filter1d(g0, size=width, mode="nearest")
    blk = max(1, int(round(SPUR_FLOOR_BLOCK_HZ / df)))
    nb = -(-len(grid) // blk)
    padded = np.full(nb * blk, np.nan, dtype=np.float32)
    padded[:len(grid)] = np.where(valid, sm, np.nan)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        floor = np.nanmedian(padded.reshape(nb, blk), axis=1)
        floor_db = 10.0 * np.log10(np.maximum(np.repeat(floor, blk)[:len(grid)], 1e-30))
        sm_db = 10.0 * np.log10(np.maximum(sm, 1e-30))
        core = valid & (sm_db - floor_db >= SPUR_THRESH_DB)
    region = maximum_filter1d(core.astype(np.uint8), size=width) > 0
    mask = region & valid
    return np.where(mask, grid, 0.0).astype(np.float32)


def spur_clusters(lines, df, lo_hz, gap=20):
    """Group the stored spur points into clusters (points more than gap apart start a new cluster). Each cluster
    gives its peak frequency and level, its width and its point count, sorted by frequency."""
    idx = np.nonzero(lines)[0]
    if idx.size == 0:
        return []
    breaks = np.nonzero(np.diff(idx) > gap)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, idx.size - 1]
    out = []
    for a, b in zip(starts, ends):
        seg = idx[a:b + 1]
        k = int(seg[int(np.argmax(lines[seg]))])
        out.append({
            "peak_hz": lo_hz + k * df,
            "peak_db": 10.0 * math.log10(float(lines[k])),
            "width_hz": float((seg[-1] - seg[0]) * df),
            "points": int(seg.size),
        })
    out.sort(key=lambda c: c["peak_hz"])
    return out

