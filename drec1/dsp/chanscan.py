"""Channel scan: tune to each frequency in scan_list.csv in turn and listen on it for MON_ON_DB above the channel's
background. The first signal found is recorded as FM audio, up to what is left of CHAN_REC_S seconds for that channel.
The scan then moves on to the next channel, whether or not the signal has dropped. A channel that has yielded CHAN_REC_S
seconds of audio in this run is not recorded again in it. Detections count only within CHAN_BAND_HZ of the channel."""

import csv
import os
import time
import wave

import numpy as np

from drec1.dsp.monitor import (MON_BLOCK_S, MON_DWELL_S, MON_MIN_EVENT_S, MON_ON_DB, MON_SETTLE_S, MON_SMOOTH_HZ,
                               MON_STEP_S, Monitor, _utc, find_signals)
from drec1.dsp.spurmap import SPUR_NFFT, USABLE, spur_sub_values

CHAN_LIST = "scan_list.csv"     # frequencies in MHz, one per line, with a header "freq"
CHAN_LOG = "chanscan_log.txt"
CHAN_REC_S = 4.0                # audio recorded per channel in one scan run
CHAN_BAND_HZ = 7500.0           # detections this close to the channel frequency count
_HEADERS = ("freq", "frequency", "freq_mhz", "frequency_mhz")


def _wav_seconds(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / w.getframerate()


def _rename_unique(path):
    """Give a closed recording its own name, with its sidecar. Returns the new WAV path."""
    base = path[:-4]
    k = 1
    while os.path.exists(f"{base}_{k}.wav"):
        k += 1
    new = f"{base}_{k}"
    os.replace(path, new + ".wav")
    if os.path.exists(base + "_info.json"):
        os.replace(base + "_info.json", new + "_info.json")
    return new + ".wav"


def read_scan_list(path):
    """Frequencies (Hz, in file order) and notes about lines that were skipped."""
    freqs, notes = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        first = True
        for n, row in enumerate(csv.reader(f), 1):
            cells = [c.strip() for c in row if c.strip()]
            if not cells:
                continue
            try:
                mhz = float(cells[0])
            except ValueError:
                if first and cells[0].lower() in _HEADERS:
                    first = False
                    continue
                notes.append(f"{CHAN_LIST} line {n}: '{cells[0]}' is not a frequency, skipped")
                first = False
                continue
            first = False
            freqs.append(int(round(mhz * 1e6)))
    return freqs, notes


class ChannelScan:
    """State machine. process() is called from the GUI timer and reads only samples that have arrived since the
    last call. tune_fn(hz) retunes and returns False if the receiver refuses. aud is an AudioRecorder that the
    caller owns and closes. log(lines) receives log lines."""

    def __init__(self, ring, rate, tune_fn, lines, lo_hz, df_map, aud, log, channels):
        self.ring = ring
        self.rate = float(rate)
        self.tune_fn = tune_fn
        self.lines = lines              # spur map points, or None
        self.lo_hz = float(lo_hz)
        self.df_map = float(df_map)
        self.aud = aud
        self.log = log
        self.channels = list(channels)
        self.rec_s = [0.0] * len(self.channels)     # audio seconds recorded per channel in this run
        self.nfft = SPUR_NFFT
        self.hop = self.nfft // 4
        self.win = np.hanning(self.nfft).astype(np.float32)
        self.df = self.rate / self.nfft
        offs = (np.arange(self.nfft) - self.nfft // 2) * self.df
        self.kk = np.nonzero(np.abs(offs) <= USABLE * self.rate)[0]
        self.offs = offs[self.kk]
        nsm = max(1, int(round(MON_SMOOTH_HZ / self.df)))
        self.nsm = nsm if nsm % 2 else nsm + 1
        self.block_n = int(round(MON_BLOCK_S * self.rate))
        self.step_n = int(round(MON_STEP_S * self.rate))
        self.nsteps = int(round((MON_DWELL_S - MON_BLOCK_S) / MON_STEP_S)) + 1
        self.settle_n = int(round(MON_SETTLE_S * self.rate))
        self.state = "idle"             # idle, dwell or rec
        self.i = 0
        self.tune_hz = None
        self.blk_start = 0
        self.blk_done = 0
        self.rec = None
        self.n_files = 0

    # ---- power and detection, as in Monitor

    def _power(self, start):
        seg = self.ring.read(start, self.block_n)
        if seg is None:
            return None
        frames = np.lib.stride_tricks.sliding_window_view(seg, self.nfft)[::self.hop]
        X = np.fft.fftshift(np.fft.fft(frames * self.win, axis=1), axes=1)[:, self.kk]
        return (X.real * X.real + X.imag * X.imag).mean(axis=0).astype(np.float64)

    def _channel_run(self, P):
        """Strongest signal in this block that overlaps the channel, or None."""
        if self.lines is not None:
            sub = spur_sub_values(self.lines, self.lo_hz, self.df_map, self.rate, self.nfft, self.tune_hz, self.kk)
            P = np.maximum(P - sub, 0.0)
        _, runs = find_signals(P, self.tune_hz + self.offs, self.df, self.nsm, on_db=MON_ON_DB)
        f = self.tune_hz
        here = [r for r in runs if r["hi"] >= f - CHAN_BAND_HZ and r["lo"] <= f + CHAN_BAND_HZ]
        return max(here, key=lambda r: r["db"]) if here else None

    def _log(self, lines):
        if lines:
            self.log(lines)

    def _done(self, i):
        return self.rec_s[i] >= CHAN_REC_S - 0.05

    # ---- control

    def start(self):
        self.state = "dwell"
        self.aud.listen = True          # demodulate between recordings so the recorder follows the receiver
        self.log([f"{_utc(time.time())} UTC  channel scan started  {len(self.channels)} channels from {CHAN_LIST}  "
                  f"{CHAN_REC_S:g} s recorded per channel  threshold {MON_ON_DB:g} dB  dwell {MON_DWELL_S:g} s  "
                  f"spur map {'subtracted' if self.lines is not None else 'not available'}"])
        self.i = 0
        self._next_channel()

    def stop(self, reason="channel scan stopped"):
        if self.state == "idle":
            return
        if self.rec is not None:
            self._finish_rec("scan stopped")
        self.state = "idle"
        self.log([f"{_utc(time.time())} UTC  {reason}  {self.n_files} recordings"])

    def describe(self):
        n = len(self.channels)
        if self.state == "rec" and self.rec is not None:
            el = (self.ring.total - self.rec["t0"]) / self.rate
            return (f"Channel scan: recording {self.channels[self.i] / 1e6:.4f} MHz, "
                    f"{el:.1f} of {self.rec['allowed']:.1f} s")
        return (f"Channel scan: {self.channels[self.i] / 1e6:.4f} MHz ({self.i + 1} of {n}), "
                f"{self.n_files} recordings")

    def _next_channel(self):
        n = len(self.channels)
        for k in range(n):
            j = (self.i + k) % n
            if not self._done(j):
                self.i = j
                self._begin_channel()
                return
        self.stop(f"all {n} channels have {CHAN_REC_S:g} s recorded")

    def _begin_channel(self):
        hz = self.channels[self.i]
        if not self.tune_fn(hz):
            self.stop(f"channel scan stopped: tuning to {hz / 1e6:.3f} MHz failed")
            return
        self.tune_hz = hz
        self.blk_start = self.ring.total + self.settle_n
        self.blk_done = 0
        self.state = "dwell"

    def _start_rec(self, run, t_det):
        allowed = CHAN_REC_S - self.rec_s[self.i]
        self.aud.listen = False
        self._log(self.aud.retarget(self.tune_hz, -CHAN_BAND_HZ, CHAN_BAND_HZ))
        self._log(self.aud.set_manual(True))
        self.rec = {"t0": self.ring.total, "end": self.ring.total + int(round(allowed * self.rate)),
                    "allowed": allowed, "lo": run["lo"], "hi": run["hi"], "peak": run["peak"],
                    "db": run["db"], "t_det": t_det}
        self.state = "rec"

    def _finish_rec(self, reason):
        """Stop the recording and keep its file if it is long enough. Returns the seconds kept."""
        r = self.rec
        self.rec = None
        self._log(self.aud.drain())         # writes everything received up to now
        path = self.aud.rec["path"] if self.aud.rec is not None else None
        self._log(self.aud.set_manual(False))
        self.aud.listen = True              # back to demodulate-only until the next recording
        if path is None or not os.path.exists(path):
            return 0.0
        dur = _wav_seconds(path)
        if dur < MON_MIN_EVENT_S:
            Monitor._delete_audio(path)
            return 0.0
        path = _rename_unique(path)         # the recorder names files by start second, so two could share a name
        self.rec_s[self.i] += dur
        self.n_files += 1
        self.log([f"{_utc(time.time())} UTC  {self.channels[self.i] / 1e6:.4f} MHz  peak {r['peak'] / 1e6:.4f} MHz  "
                  f"{r['db']:.1f} dB over median  recorded {dur:.1f} s ({reason})  "
                  f"channel total {self.rec_s[self.i]:.1f} of {CHAN_REC_S:g} s  audio {os.path.basename(path)}"])
        return dur

    def _end_rec(self, reason):
        self._finish_rec(reason)
        self.i = (self.i + 1) % len(self.channels)
        self._next_channel()

    def process(self):
        while self.state != "idle":
            total = self.ring.total
            if self.state == "rec" and total >= self.rec["end"]:
                self._end_rec("limit reached")
                continue
            if total < self.blk_start + self.block_n:
                break
            P = self._power(self.blk_start)
            if P is None:               # overwritten before it was read
                if self.state == "rec":
                    self._end_rec("samples overwritten")
                else:
                    self._begin_channel()
                continue
            start = self.blk_start
            self.blk_start += self.step_n
            run = self._channel_run(P)
            if self.state == "dwell":
                self.blk_done += 1
                if run is not None:
                    self._start_rec(run, start)
                elif self.blk_done >= self.nsteps:
                    self.i = (self.i + 1) % len(self.channels)
                    self._next_channel()
            elif run is None:
                self._end_rec("signal dropped")
            elif run["db"] > self.rec["db"]:
                self.rec["db"], self.rec["peak"] = run["db"], run["peak"]
        if self.state != "idle":
            self._log(self.aud.drain())
