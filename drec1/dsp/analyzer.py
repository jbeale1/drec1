"""Waterfall and spectrum processing: FFT rows, time averaging and the background tracker."""

import numpy as np

from drec1.dsp.spurmap import spur_sub_values
from drec1.dsp.txtest import TxDetector


MAX_DISPLAY_COLS = 2048

BG_TAU_S = 60.0                 # background tracker time constant

BG_GATE_DB = 6.0                # bins this far above the background are treated as signal

BG_GATE_MAX_S = 120.0           # a bin held above the gate this long is taken as new background

SPEC_AVG_S = 15.0                # time constant of the averaged spectrum trace


class Analyzer:
    def __init__(self, ring, rate, nfft, avg_s=1.0):
        self.ring = ring
        self.rate = rate
        self.nfft = nfft
        self.hop = nfft // 2
        self.win = np.hanning(nfft).astype(np.float32)
        self.max_frames = max(1, 2_000_000 // nfft)
        self.freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / rate))
        self.row_s = self.hop / rate                                 # seconds per waterfall row
        self.avg_s = avg_s
        self.alpha = min(1.0, self.row_s / max(avg_s, self.row_s))   # time-average weight
        self.avg_on = True      # time averaging requested (see set_avg)
        self.next_pos = None
        self.ema = None         # time-averaged power, per bin
        self.bg = None          # background level, dB, per bin
        self.gated_s = None     # seconds each bin has spent above the gate
        self.n_rows = 0         # rows since configure()
        self.raw = True        # True: absolute power; False: power above background (SNR)
        self.ema_long = None    # longer time average of power, for the averaged spectrum trace
        self.long_alpha = min(1.0, self.row_s / max(SPEC_AVG_S, self.row_s))
        self.spec_avg_db = None
        self.keep = None
        self.group = 1
        self.freq_khz = None
        self.peak_db = None     # peak hold of the displayed trace, per bin; cleared by configure()

        self.skip_tx = False      # Tx Test mode
        self.tx = None          # TxDetector, made by configure()

        self.spur = None        # (lines, lo_hz, df) of an applied spur map, or None
        self.spur_sub = None    # per displayed bin: linear power of the spur map to subtract
        self.spur_marks = None  # displayed frequencies (kHz) where the spur map is subtracted

    def set_avg(self, on):
        """Time-average the waterfall over avg_s seconds, or show each row's own power."""
        self.avg_on = on
        self.alpha = min(1.0, self.row_s / max(self.avg_s, self.row_s)) if on else 1.0

    def set_nfft(self, nfft):
        """Change the FFT size in place. The bin grid and row timing change, so configure() must
        follow to rebuild the displayed bins and reset the averages."""
        self.nfft = nfft
        self.hop = nfft // 2
        self.win = np.hanning(nfft).astype(np.float32)
        self.max_frames = max(1, 2_000_000 // nfft)
        self.freqs = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / self.rate))
        self.row_s = self.hop / self.rate
        self.long_alpha = min(1.0, self.row_s / max(SPEC_AVG_S, self.row_s))
        self.set_avg(self.avg_on)
        self.next_pos = None

    def restart_average(self):
        """Make the 15 s average equal the current live trace and restart averaging from it."""
        if self.ema is None:
            return
        self.ema_long = self.ema.copy()
        self.spec_avg_db = 10 * np.log10(self.ema_long + 1e-20) - (0.0 if self.raw else self.bg)

    def configure(self, tune_hz, lo_off, hi_off, settle_s=0.0):
        """Set the displayed bins (offsets from tuning, Hz) and reset averaging."""
        self.tune_hz = tune_hz
        self.keep = (self.freqs >= lo_off) & (self.freqs <= hi_off)
        nb = int(self.keep.sum())
        self.group = max(1, int(np.ceil(nb / MAX_DISPLAY_COLS)))
        self.freq_khz = self.reduce((tune_hz + self.freqs[self.keep]) / 1e3)
        self.tx = TxDetector(self.freq_khz, self.row_s)
        self.ema = None
        self.bg = None
        self.gated_s = None
        self.n_rows = 0
        self.ema_long = None
        self.spec_avg_db = None
        self.peak_db = None
        if settle_s > 0:
            self.next_pos = self.ring.total + int(settle_s * self.rate)
        else:
            self.next_pos = None
        self.spur_sub = self._spur_sub(tune_hz)
        self.spur_marks = self._spur_marks()

    @staticmethod
    def _shifted(a, k):
        """a moved k columns toward lower index (k > 0: the window moves up in frequency). The columns
        that come into view take the value of the nearest edge column."""
        if a is None or k == 0:
            return a
        out = np.empty_like(a)
        if k > 0:
            out[:-k] = a[k:]
            out[-k:] = a[-1]
        else:
            out[-k:] = a[:k]
            out[:-k] = a[0]
        return out

    def shift_cols(self, k, carry=True):
        """Move the displayed window by k whole display columns without resetting anything, so a slowly
        drifting signal can be followed. With carry, the averages, background and peak hold move with the
        window and stay in step with absolute frequency; without it they stay in their columns, so they are
        locked to the followed signal like the waterfall. Returns False, changing nothing, if the window would
        leave the receiver's bandwidth."""
        if self.keep is None or k == 0:
            return True
        idx = np.flatnonzero(self.keep) + k * self.group
        if idx[0] < 0 or idx[-1] >= len(self.keep):
            return False
        if abs(k) >= len(self.freq_khz):
            return False
        keep = np.zeros_like(self.keep)
        keep[idx] = True
        self.keep = keep
        self.freq_khz = self.reduce((self.tune_hz + self.freqs[self.keep]) / 1e3)
        if carry:
            for name in ("ema", "ema_long", "bg", "gated_s", "peak_db", "spec_avg_db"):
                setattr(self, name, self._shifted(getattr(self, name), k))
        self.tx = TxDetector(self.freq_khz, self.row_s)
        self.spur_sub = self._spur_sub(self.tune_hz)
        self.spur_marks = self._spur_marks()
        return True

    def set_spur(self, lines, lo_hz, df):
        """Apply a spur map: linear power on a grid of df Hz starting at lo_hz. None stops subtraction.
        configure() must follow to bind the map to the displayed bins."""
        self.spur = None if lines is None else (lines, float(lo_hz), float(df))
        self.spur_sub = None
        self.spur_marks = None

    def _spur_sub(self, tune_hz):
        """Map power for each displayed bin, at the bin's own centre frequency: four-point cubic interpolation
        between map points, which follows the window's main lobe closely enough to remove a spur."""
        if self.spur is None or self.keep is None:
            return None
        lines, lo_hz, df = self.spur
        return spur_sub_values(lines, lo_hz, df, self.rate, self.nfft, tune_hz, np.nonzero(self.keep)[0])

    def _spur_marks(self):
        """Frequencies (kHz) of the displayed columns that contain subtracted spur bins."""
        if self.spur_sub is None:
            return None
        n = len(self.spur_sub)
        m = np.zeros(n + ((-n) % self.group), dtype=bool)
        m[:n] = self.spur_sub > 0
        return self.freq_khz[m.reshape(-1, self.group).any(axis=1)]

    def reduce(self, p):
        """Average groups of bins along the last axis to limit display width."""
        g = self.group
        pad = (-p.shape[-1]) % g
        if pad:
            p = np.pad(p, [(0, 0)] * (p.ndim - 1) + [(0, pad)], mode="edge")
        return p.reshape(p.shape[:-1] + (-1, g)).mean(axis=-1)

    def process(self):
        """Return (rows_snr_db, spectrum_snr_db) for new data, or (None, None)."""
        ring, nfft, hop = self.ring, self.nfft, self.hop
        total = ring.total
        if total < nfft:
            return None, None
        if self.next_pos is None or total - self.next_pos > ring.size - nfft:
            self.next_pos = total - nfft
        avail = total - self.next_pos
        if avail < nfft:
            return None, None
        k = min((avail - nfft) // hop + 1, self.max_frames)
        seg = ring.read(self.next_pos, (k - 1) * hop + nfft)
        if seg is None:
            self.next_pos = None
            return None, None
        self.next_pos += k * hop

        frames = np.lib.stride_tricks.sliding_window_view(seg, nfft)[::hop]
        X = np.fft.fftshift(np.fft.fft(frames * self.win, axis=1), axes=1)[:, self.keep]
        p = (X.real * X.real + X.imag * X.imag).astype(np.float32)
        if self.spur_sub is not None:
            p = np.maximum(p - self.spur_sub, 0.0)           # display only: recordings and decoders read the ring
        pr = self.reduce(p)                                  # (k, ncols) linear power

        if self.ema is None:
            self.ema = pr[0].copy()
        if self.ema_long is None:
            self.ema_long = self.ema.copy()
        out = np.empty_like(pr)
        bgs = np.empty_like(pr)
        for i in range(pr.shape[0]):
            self.ema += self.alpha * (pr[i] - self.ema)      # time average
            self.ema_long += self.long_alpha * (pr[i] - self.ema_long)
            x = 10 * np.log10(self.ema + 1e-20)
            if self.bg is None:
                self.bg = x.copy()
                self.gated_s = np.zeros_like(x)
            self.n_rows += 1
            # Bins well above the background are treated as signal and do not move it, so the
            # background is unchanged when a signal ends. A bin held above the gate long enough
            # is accepted as a genuine new background.
            above = x > self.bg + BG_GATE_DB
            self.gated_s = np.where(above, self.gated_s + self.row_s, 0.0)
            move = ~above | (self.gated_s > BG_GATE_MAX_S)
            w = max(self.row_s / BG_TAU_S, 1.0 / self.n_rows)   # running mean until BG_TAU_S is reached
            self.bg = np.where(move, self.bg + w * (x - self.bg), self.bg)
            out[i] = self.ema
            bgs[i] = self.bg

        if self.raw:
            rows_db = 10 * np.log10(out + 1e-20)
            spec_db = 10 * np.log10(self.ema + 1e-20)
        else:
            rows_db = 10 * np.log10(out + 1e-20) - bgs
            spec_db = 10 * np.log10(self.ema + 1e-20) - self.bg
        self.spec_avg_db = 10 * np.log10(self.ema_long + 1e-20) - (0.0 if self.raw else self.bg)
        n0 = self.n_rows - pr.shape[0]
        for i in range(pr.shape[0]):
            counted = self.tx.feed((n0 + i + 1) * self.row_s, out[i], rows_db[i])
            if not self.skip_tx:
                counted = [rows_db[i]]
            for row in counted:
                self.peak_db = row.copy() if self.peak_db is None else np.maximum(self.peak_db, row)
        return rows_db.astype(np.float32), spec_db
