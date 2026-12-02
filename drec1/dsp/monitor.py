"""Monitor: a continuing sweep of 144-148 MHz that logs signals. Audio recording is switched off by MON_AUDIO.

The receiver dwells on each window of the band for MON_DWELL_S, as the spur map sweep does. The window is read in
blocks of MON_BLOCK_S. For each block the display's FFT and window are taken over the usable part of the window, the
spur map is subtracted as the display does, and the power is averaged over MON_SMOOTH_HZ. Frequencies MON_ON_DB or more
above the window's median level are signal. The first block that shows one starts a capture: the receiver is tuned to
the signal's centre and stays there until the signal ends or MON_HOLD_MAX_S has passed. An event is logged only if it
lasted MON_MIN_EVENT_S or more. After every event, whether the signal ended or the hold limit was reached, the sweep
moves on to the next window, so the receiver always scans upward through the band."""

import os
import time
from datetime import datetime, timezone

import numpy as np
from scipy.ndimage import uniform_filter1d

from drec1.dsp.spurmap import SPUR_NFFT, USABLE, spur_sub_values, sweep_centres

MON_DWELL_S = 4.0               # time the receiver spends on each window
MON_SETTLE_S = 0.5              # samples after a retune are not used
MON_CAPTURE_SETTLE_S = 0.1      # the same, before a capture's audio starts
MON_BLOCK_S = 0.5               # length of each block examined
MON_STEP_S = 0.25               # blocks start this often, so they overlap
MON_ON_DB = 10.0                # level above the window's median that counts as signal
MON_SMOOTH_HZ = 300.0           # power is averaged over this width before the comparison
MON_MIN_EVENT_S = 1.0           # shorter events are not logged
MON_AUDIO = False               # record audio per event (a WAV and a JSON sidecar); off: log only
MON_AUDIO_MAX_S = 5.0           # audio recorded per event, when MON_AUDIO is on
MON_HOLD_MAX_S = MON_DWELL_S    # the receiver stays on one signal at most this long, then the sweep moves on
MON_MARGIN_HZ = 1000.0          # a detection this close to an event's band belongs to that event
MON_LOG = "monitor_log.txt"


def find_signals(P, freqs, df, nsm, on_db=MON_ON_DB):
    """Signals in one block. P: linear power per usable bin, spur map already subtracted. freqs: absolute frequency
    of each bin, Hz, ascending. nsm: smoothing length in bins, odd. Returns (median level dB, runs); each run has
    lo, hi and peak (Hz) and db, its peak level above the median."""
    S = uniform_filter1d(P, nsm, mode="nearest")
    Sdb = 10.0 * np.log10(np.maximum(S, 1e-30))
    floor = float(np.median(Sdb))
    idx = np.flatnonzero(Sdb - floor >= on_db)
    runs = []
    if idx.size == 0:
        return floor, runs
    gaps = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps, [idx.size - 1]))
    for s, e in zip(starts, ends):
        a, b = idx[s], idx[e]
        p = a + int(np.argmax(Sdb[a:b + 1]))
        runs.append({"lo": float(freqs[a]) - df / 2, "hi": float(freqs[b]) + df / 2,
                     "peak": float(freqs[p]), "db": float(Sdb[p] - floor)})
    return floor, runs


def _utc(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Monitor:
    """The sweep and capture state machine. process() is called from the GUI timer and reads only the samples
    that have arrived since the last call. tune_fn(hz) retunes the receiver and the display and returns False if
    the receiver refuses. aud is an AudioRecorder owned by the monitor, or None for no audio. log(lines) receives
    log lines."""

    def __init__(self, ring, rate, tune_fn, lines, lo_hz, df_map, aud, log, centres=None):
        self.ring = ring
        self.rate = float(rate)
        self.tune_fn = tune_fn
        self.lines = lines              # spur map points (see spurmap.spur_lines), or None
        self.lo_hz = float(lo_hz)
        self.df_map = float(df_map)
        self.aud = aud
        self.log = log
        self.centres = list(centres) if centres is not None else sweep_centres(rate)
        self.nfft = SPUR_NFFT
        self.hop = self.nfft // 4
        self.win = np.hanning(self.nfft).astype(np.float32)
        self.df = self.rate / self.nfft
        offs = (np.arange(self.nfft) - self.nfft // 2) * self.df
        self.kk = np.nonzero(np.abs(offs) <= USABLE * self.rate)[0]      # bins used, fftshift-ed indices
        self.offs = offs[self.kk]                                        # Hz from the window centre
        nsm = max(1, int(round(MON_SMOOTH_HZ / self.df)))
        self.nsm = nsm if nsm % 2 else nsm + 1
        self.block_n = int(round(MON_BLOCK_S * self.rate))
        self.step_n = int(round(MON_STEP_S * self.rate))
        self.nsteps = int(round((MON_DWELL_S - MON_BLOCK_S) / MON_STEP_S)) + 1   # blocks per window
        self.settle_n = int(round(MON_SETTLE_S * self.rate))
        self.cap_settle_n = int(round(MON_CAPTURE_SETTLE_S * self.rate))
        self.state = "idle"             # idle, sweep, cap_wait or cap
        self.i = 0
        self.tune_hz = None
        self.blk_start = 0
        self.blk_done = 0
        self.ev = None
        self.n_logged = 0
        self.ref_wall = time.time()
        self.ref_idx = 0

    # ---- time and power

    def _wall(self, idx):
        t = self.ring.wall_at(int(idx), self.rate)
        return t if t is not None else time.time()

    def _power(self, start):
        """Power per usable bin, averaged over the frames of one block starting at sample start, or None if the
        samples are no longer in the ring."""
        seg = self.ring.read(start, self.block_n)
        if seg is None:
            return None
        frames = np.lib.stride_tricks.sliding_window_view(seg, self.nfft)[::self.hop]
        X = np.fft.fftshift(np.fft.fft(frames * self.win, axis=1), axes=1)[:, self.kk]
        return (X.real * X.real + X.imag * X.imag).mean(axis=0).astype(np.float64)

    def _detect(self, P):
        if self.lines is not None:
            sub = spur_sub_values(self.lines, self.lo_hz, self.df_map, self.rate, self.nfft, self.tune_hz, self.kk)
            P = np.maximum(P - sub, 0.0)
        return find_signals(P, self.tune_hz + self.offs, self.df, self.nsm)

    def _log_aud(self, lines):
        if lines:
            self.log(lines)

    # ---- control

    def start(self):
        self.ref_wall = time.time()
        self.ref_idx = self.ring.total
        self.n_logged = 0
        self.i = 0
        self.log([f"{_utc(self.ref_wall)} UTC  monitor started  {self.centres[0] / 1e6:.3f}-"
                  f"{(self.centres[-1] + 0.4 * self.rate) / 1e6:.3f} MHz  {len(self.centres)} windows of "
                  f"{MON_DWELL_S:g} s  threshold {MON_ON_DB:g} dB over the window median  spur map "
                  f"{'subtracted' if self.lines is not None else 'not available'}"])
        self._begin_window()

    def stop(self, reason="monitor stopped"):
        if self.state == "idle":
            return
        if self.ev is not None:
            self._end_event("monitor stopped", resume=False)
        self.state = "idle"
        if self.aud is not None:
            self._log_aud(self.aud.close())
        self.log([f"{_utc(time.time())} UTC  {reason}  {self.n_logged} events logged"])

    def describe(self):
        """One line for the status bar."""
        if self.state == "sweep":
            return (f"Monitor: window {self.i + 1} of {len(self.centres)}, {self.tune_hz / 1e6:.3f} MHz, "
                    f"{self.n_logged} events logged")
        if self.ev is not None:
            dur = (self.ring.total - self.ev["t_on"]) / self.rate
            mid = 0.5 * (self.ev["lo"] + self.ev["hi"])
            return (f"Monitor: signal at {mid / 1e6:.4f} MHz, {dur:.1f} s so far, "
                    f"{self.n_logged} events logged")
        return "Monitor: idle"

    def process(self):
        """Read every block that has arrived and advance the state machine."""
        while self.state != "idle":
            total = self.ring.total
            if self.state == "sweep":
                if total < self.blk_start + self.block_n:
                    break
                self._sweep_block()
            elif self.state == "cap_wait":
                if total < self.blk_start:
                    break
                self._capture_start()
            else:
                if total < self.blk_start + self.block_n:
                    break
                self._capture_block()
            if self.ev is not None and self.ev["aud_on"]:
                if (self.ring.total - self.ev["aud_t0"]) / self.rate >= MON_AUDIO_MAX_S:
                    self._stop_audio()
        if self.ev is not None and self.ev["aud_on"]:
            self._log_aud(self.aud.process())

    def _begin_window(self):
        hz = self.centres[self.i]
        if not self.tune_fn(hz):
            self.stop(f"monitor stopped: tuning to {hz / 1e6:.3f} MHz failed")
            return
        self.tune_hz = hz
        self.blk_start = self.ring.total + self.settle_n
        self.blk_done = 0
        self.state = "sweep"

    def _sweep_block(self):
        start = self.blk_start
        P = self._power(start)
        if P is None:                   # overwritten before it was read: measure this window again
            self._begin_window()
            return
        self.blk_start += self.step_n
        self.blk_done += 1
        _, runs = self._detect(P)
        if runs:
            self._start_event(max(runs, key=lambda r: r["db"]), start)
        elif self.blk_done >= self.nsteps:
            self.i = (self.i + 1) % len(self.centres)
            self._begin_window()

    def _start_event(self, run, t_on):
        self.ev = {"lo": run["lo"], "hi": run["hi"], "peak": run["peak"], "db": run["db"],
                   "t_on": t_on, "t_last": t_on + self.block_n,
                   "aud_on": False, "aud_t0": 0, "aud_stop": 0, "aud_path": None}
        mid = int(round(0.5 * (run["lo"] + run["hi"])))
        if not self.tune_fn(mid):
            self._end_event("could not tune to the signal", resume=True)
            return
        self.tune_hz = mid
        self.blk_start = self.ring.total + self.cap_settle_n
        self.state = "cap_wait"

    def _capture_start(self):
        if self.aud is not None:
            self.aud.retarget(self.tune_hz, -0.4 * self.rate, 0.4 * self.rate)
            self._log_aud(self.aud.set_manual(True))
            self.ev["aud_on"] = True
            self.ev["aud_t0"] = self.blk_start
        self.state = "cap"

    def _capture_block(self):
        ev = self.ev
        start = self.blk_start
        P = self._power(start)
        if P is None:
            self._end_event("samples overwritten", resume=True)
            return
        self.blk_start += self.step_n
        _, runs = self._detect(P)
        here = [r for r in runs
                if r["hi"] >= ev["lo"] - MON_MARGIN_HZ and r["lo"] <= ev["hi"] + MON_MARGIN_HZ]
        if not here:
            self._end_event("signal ended", resume=True)
            return
        ev["t_last"] = start + self.block_n
        top = max(here, key=lambda r: r["db"])
        if top["db"] > ev["db"]:
            ev["db"], ev["peak"] = top["db"], top["peak"]
        if (ev["t_last"] - ev["t_on"]) / self.rate >= MON_HOLD_MAX_S:
            self._end_event("held for the longest allowed time", resume=True)

    def _stop_audio(self):
        ev = self.ev
        self._log_aud(self.aud.drain())         # opens the file if it has not been opened yet
        if self.aud.rec is not None:
            ev["aud_path"] = self.aud.rec["path"]
        ev["aud_stop"] = self.ring.total
        ev["aud_on"] = False
        self._log_aud(self.aud.set_manual(False))

    def _end_event(self, reason, resume):
        ev = self.ev
        if ev["aud_on"]:
            self._stop_audio()
        self.ev = None
        dur = (ev["t_last"] - ev["t_on"]) / self.rate
        if dur >= MON_MIN_EVENT_S:
            audio = ""
            if ev["aud_path"]:
                secs = min(MON_AUDIO_MAX_S, (ev["aud_stop"] - ev["aud_t0"]) / self.rate)
                audio = f"  audio {os.path.basename(ev['aud_path'])} {secs:.1f} s"
            self.n_logged += 1
            self.log([f"{_utc(self._wall(ev['t_on']))} UTC  {ev['lo'] / 1e6:.4f}-{ev['hi'] / 1e6:.4f} MHz  "
                      f"peak {ev['peak'] / 1e6:.4f} MHz  {ev['db']:.1f} dB over median  "
                      f"width {(ev['hi'] - ev['lo']) / 1e3:.1f} kHz  duration {dur:.1f} s  ({reason}){audio}"])
        else:
            self._delete_audio(ev["aud_path"])
        if resume and self.state != "idle":
            self.i = (self.i + 1) % len(self.centres)
            self._begin_window()

    @staticmethod
    def _delete_audio(path):
        if not path:
            return
        for p in (path, path[:-4] + "_info.json"):
            try:
                os.remove(p)
            except OSError:
                pass
