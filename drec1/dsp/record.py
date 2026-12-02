"""Triggered recorders: raw IQ as float WAV, and demodulated audio as 16-bit WAV."""

import json
import math
import os
import struct
import threading
import time
from datetime import datetime, timezone

import numpy as np
import scipy.signal as ssig

from drec1.dsp.ring import RingBuffer


# ---- IQ recorder: triggered raw capture of the displayed span, written as a WAV file

SPAN_HEADROOM = 1.25            # IQ at display span: output rate = 1.25 x the displayed span
SPAN_ATTEN_DB = 60.0            # stopband attenuation of the span resampler
IQ_NFFT = 4096                  # trigger statistic FFT: 47 Hz bins at 192 kS/s

IQ_AVG_S = 0.03                 # power is averaged over this before the statistic; short, so the stop is not delayed

IQ_WARM_S = 1.0                 # no triggering until the averages have settled

IQ_FLOOR_TAU_S = 10.0           # background level follows slow changes over about this time

IQ_ON_DB = 10.0                 # a peak this far above the background starts a recording

IQ_OFF_DB = 4.0                 # below this the span counts as background again

IQ_ON_MIN_S = 0.05              # the peak must stay above IQ_ON_DB this long

IQ_PRE_S = 0.25                  # written before the carrier first rises above the background

IQ_POST_S = 0.25                 # written after the span returns to background

IQ_MAX_S = 600.0                # longest single-transmission recording allowed


def iq_utc(t, iso=False):
    d = datetime.fromtimestamp(t, timezone.utc)
    return d.isoformat(timespec="milliseconds") if iso else d.strftime("%H:%M:%S")


def wav_float_header(rate, data_bytes):
    """44-byte WAV header: 2 channels (I, Q), 32-bit IEEE float, interleaved."""
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + data_bytes, b"WAVE", b"fmt ",
                       16, 3, 2, rate, rate * 8, 8, 32, b"data", data_bytes)


class IqRecorder:
    """Triggered IQ capture of the displayed span, wherever the receiver is tuned. Every new block of
    samples goes into a pre-roll ring. Per FFT frame, the statistic is the strongest bin in the span,
    relative to the span's median, after averaging. A recording starts when the statistic rises
    IQ_ON_DB above a slowly tracked background, beginning IQ_PRE_S before the rise. It ends IQ_POST_S
    after the statistic falls back within IQ_OFF_DB of the background, or at IQ_MAX_S.
    Output: WAV (left = I, right = Q, receiver sample rate) and a JSON sidecar."""

    def __init__(self, ring, rate, outdir, threaded=False, pre_s=IQ_PRE_S, post_s=IQ_POST_S):
        self._lock = threading.RLock()      # held by every call that touches the recording state
        self._log = []                      # log lines from the worker thread, taken by take_log()
        self._progress = 0                  # receiver frames handled by the last block
        self._run = False
        self._thread = None
        self.ring = ring
        self.rate = rate
        self.outdir = outdir
        self.pre_s = float(pre_s)           # seconds written before the signal starts
        self.post_s = float(post_s)         # seconds written after the signal drops back to background
        self.nfft = IQ_NFFT
        self.hop = IQ_NFFT // 2
        self.win = np.hanning(self.nfft).astype(np.float32)
        self.freqs = np.fft.fftshift(np.fft.fftfreq(self.nfft, 1.0 / rate))
        self.alpha = min(1.0, (self.hop / rate) / IQ_AVG_S)
        self.pre_n = int(self.pre_s * rate)
        self.pre_size = self.pre_n + int(3.0 * rate) + self.nfft
        self.mask = None
        self.tune_hz = 0
        self.lo_off = self.hi_off = 0.0
        self.manual = False              # Rec IQ button: record continuously, ignoring the signal trigger
        self._win = None                 # tuning, span and mode last passed to retarget
        self.span_mode = False           # IQ at display span: record resampled to the displayed span
        self._span_setup()
        self.rec = None
        self.restart("recorder started")
        if threaded:                        # the IQ recorder runs on its own thread, off the display thread
            self._run = True
            self._thread = threading.Thread(target=self._worker, name="iq-recorder", daemon=True)
            self._thread.start()

    def retarget(self, tune_hz, lo_off, hi_off, span_mode=False):
        with self._lock:
            return self._retarget(tune_hz, lo_off, hi_off, span_mode)

    def _retarget(self, tune_hz, lo_off, hi_off, span_mode=False):
        """New tuning, displayed span or recording mode: the statistic is taken over the new span from scratch.
        The window already in use changes nothing, so a recording in progress is not cut short."""
        win = (int(tune_hz), lo_off, hi_off, bool(span_mode))
        if win == self._win:
            return []
        self._win = win
        self.tune_hz = int(tune_hz)
        self.lo_off, self.hi_off = lo_off, hi_off
        self.span_mode = bool(span_mode)
        self._span_setup()
        self.mask = (self.freqs >= lo_off) & (self.freqs <= hi_off)
        return self.restart("tuning, span or recording mode changed")

    def close(self):
        self._stop_thread()
        with self._lock:
            return self.restart("recorder off")

    def _stop_thread(self):
        self._run = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def take_log(self):
        """Log lines the worker thread has produced since the last call."""
        with self._lock:
            lines, self._log = self._log, []
        return lines

    def _worker(self):
        while self._run:
            with self._lock:
                lines = self._process_block()
                if lines:
                    self._log.extend(lines)
                busy = self._progress > 0
            if not busy:
                time.sleep(0.01)

    def set_manual(self, on):
        """Rec IQ button. On: a recording starts now and runs until turned off, whatever the signal does.
        Off: every sample received so far is written and the file closed. Returns log lines."""
        with self._lock:
            if on:
                self.manual = True
                return []
            lines = self.drain()
            self.manual = False
            if self.rec is not None:
                lines += self._finish("Rec IQ off")
            return lines

    def restart(self, reason):
        """Forget the background and the pre-roll. A recording in progress is closed; returns its log lines."""
        with self._lock:
            return self._restart(reason)

    def _restart(self, reason):
        """restart's work, with the lock held."""
        lines = self._finish(reason) if self.rec is not None else []
        self.pos = None
        self.base = 0
        self.pre = RingBuffer(self.pre_size)
        self.ema = None
        self.s_floor = None
        self.n_floor = 0
        self.n_frames = 0
        self.on_start = None
        self.on_run = 0
        self.stop_abs = None
        self.rearm = False
        self.o_buf = RingBuffer((int((self.pre_s + 3.0) * self.out_rate) + int(200 * self.hop / self.step) + 2)
                                if self.span_on else 1)     # span mode: resampled stream, pre-roll included
        pad = self.r_half if self.span_on else 0            # the kernel reads zeros before the first sample
        self.rs_in = np.zeros(pad, dtype=np.complex128)     # span mode: mixed receiver samples still needed
        self.rs_u0 = -pad                                   # receiver sample index (from base) of rs_in[0]
        self.rs_n = 0                                       # receiver samples received since base
        self.rs_j = 0                                       # next output sample to produce
        self.mix_ph = 0.0
        return lines

    def process(self, now=None):
        """Read the next block of new samples (at most 200 FFT frames), update the statistic and the recording.
        Returns log lines."""
        with self._lock:
            return self._process_block(now)

    def drain(self, now=None):
        """Read every sample received so far, block after block. Returns log lines."""
        with self._lock:
            out = []
            while True:
                out += self._process_block(now)
                if self._progress == 0:
                    return out

    def _process_block(self, now=None):
        """One block of new samples. The caller holds the lock."""
        self._progress = 0
        ring, n, hop = self.ring, self.nfft, self.hop
        out = []
        if self.mask is None or not self.mask.any() or ring.total < n:
            return out
        now = time.time() if now is None else now
        total = ring.total
        if self.pos is None or total - self.pos > ring.size - n:
            out += self.restart("samples lost")
            self.pos = total - n
            self.base = self.pos
        avail = total - self.pos
        if avail < n:
            return out
        k = min((avail - n) // hop + 1, 200)
        self._progress = k
        seg = ring.read(self.pos, (k - 1) * hop + n)
        if seg is None:
            return out + self.restart("samples overwritten")
        base_abs = self.pos
        self.pos += k * hop
        self.pre.push(seg[:k * hop])
        self._span_produce(seg[:k * hop])
        frames = np.lib.stride_tricks.sliding_window_view(seg, n)[::hop] * self.win
        X = np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)[:, self.mask]
        P = X.real * X.real + X.imag * X.imag
        for i in range(k):
            self._frame(P[i], base_abs + i * hop + n // 2, now, out)
        if self.manual:                  # Rec IQ: a recording runs whatever the signal does
            self.stop_abs = None
            if self.rec is None:             # from the start of this read: nothing received since the click is lost
                self._open(base_abs, now, out, manual=True)
        out += self._writes()
        return out

    def _span_setup(self):
        """IQ at display span: the output rate is the display span plus 25 %, rounded up to a multiple of 250 Hz,
        so the stopband can start at the output's Nyquist frequency and nothing out of band folds into the file.
        Off, or when the span is nearly the whole receiver bandwidth, the file keeps the receiver rate."""
        self.span_on = False
        self.out_rate = self.rate
        self.step = 1.0
        self.centre_off = 0.0
        if not self.span_mode:
            return
        span = self.hi_off - self.lo_off
        out = int(math.ceil(SPAN_HEADROOM * span / 250.0) * 250)
        R = int(round(self.rate))
        if span <= 0 or out >= R:
            return
        self.span_on = True
        self.out_rate = out
        self.step = R / out                               # receiver samples per output sample
        self.centre_off = 0.5 * (self.lo_off + self.hi_off)
        p, s = span / 2.0, out / 2.0                      # passband and stopband edges, Hz
        cut = 0.5 * (p + s) / R                           # kernel cutoff, cycles per receiver sample
        dw = 2.0 * math.pi * (s - p) / R                  # transition width, radians per receiver sample
        ntaps = (SPAN_ATTEN_DB - 8.0) / (2.285 * dw) + 1.0
        L = max(8, int(math.ceil(ntaps / 2.0)))
        self.r_half, self.r_int = L, R
        self.r_beta = 0.1102 * (SPAN_ATTEN_DB - 8.7)      # Kaiser window shape for that attenuation
        self.r_i0 = float(np.i0(self.r_beta))
        self.r_dphi = -2.0 * math.pi * self.centre_off / R    # mixer: display centre to 0 Hz
        # Output j sits at receiver sample (j*R)/out, a fraction ((j*R) mod out)/out past its tap. That fraction takes
        # only out/g values (g = gcd(R, out)), so the kernel row for each is computed once, here.
        self.r_g = math.gcd(R, out)
        frac = (np.arange(out // self.r_g) * self.r_g) / out
        offs = np.arange(-L + 1, L + 1)
        tau = frac[:, None] - offs[None, :]
        h = 2.0 * cut * np.sinc(2.0 * cut * tau)
        h *= np.i0(self.r_beta * np.sqrt(np.clip(1.0 - (tau / L) ** 2, 0.0, None))) / self.r_i0
        h /= h.sum(axis=1, keepdims=True)
        self.r_H = h

    def _span_produce(self, x):
        """Span mode: mix the new receiver samples x so the display centre sits at 0 Hz, then interpolate them to the
        output rate with the precomputed kernel rows. Output j is at receiver sample (j*R)/out."""
        if not self.span_on or len(x) == 0:
            return
        n = len(x)
        ph = self.mix_ph + self.r_dphi * np.arange(n)
        self.mix_ph = float((self.mix_ph + self.r_dphi * n) % (2.0 * math.pi))
        self.rs_in = np.concatenate([self.rs_in, x.astype(np.complex128) * np.exp(1j * ph)])
        self.rs_n += n
        L, R, out = self.r_half, self.r_int, self.out_rate
        last = self.rs_n - 1                              # newest receiver sample held
        # outputs whose whole kernel has arrived: (j*R)//out + L <= last, solved in integers
        j_end = ((last - L + 1) * out - 1) // R + 1
        if j_end <= self.rs_j:
            return
        j = np.arange(self.rs_j, j_end, dtype=np.int64)
        i0 = (j * R) // out
        rows = ((j * R) % out) // self.r_g
        start = i0 - (L - 1) - self.rs_u0                 # buffer index of the first tap of each output
        W = np.lib.stride_tricks.sliding_window_view(self.rs_in, 2 * L)[start]
        self.o_buf.push(np.einsum("ij,ij->i", W, self.r_H[rows]).astype(np.complex64))
        self.rs_j = j_end
        cut = max(0, ((self.rs_j * R) // out) - L + 1 - self.rs_u0)
        if cut:
            self.rs_in = self.rs_in[cut:]
            self.rs_u0 += cut

    def _rec_full_index(self, rec):
        """Receiver sample index (ring index) at the write position of a recording."""
        if rec.get("span"):
            return int(rec["origin"] + rec["wpos"] * rec["step"])
        return rec["wpos"]

    def _open_span(self, onset, now, out, manual):
        """Start a recording at the output rate. The pre-roll comes from the resampled stream."""
        j_on = int(math.floor((onset - self.base) / self.step))
        j_pre = 0 if manual else int(self.pre_s * self.out_rate)
        oldest = max(0, self.o_buf.total - self.o_buf.size)
        start = max(j_on - j_pre, oldest, 0)
        t_start = self._wall(int(self.base + start * self.step), now)
        t_on = self._wall(onset, now)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(t_start))
        base = os.path.join(self.outdir, f"iq_{stamp}_{self.tune_hz / 1e3:.0f}kHz_span")
        path = base + ".wav"
        f = open(path, "wb")
        f.write(wav_float_header(self.out_rate, 0))
        self.rec = {"f": f, "path": path, "base": base, "wpos": start, "n": 0, "lost": 0,
                    "t_start": t_start, "t_onset": t_on, "manual": manual, "span": True,
                    "rate": self.out_rate, "origin": self.base, "step": self.step,
                    "centre_off": self.centre_off}
        tag = " (Rec IQ)" if manual else ""
        out.append(f"{iq_utc(t_start)} UTC  IQ recording started{tag}  {self.tune_hz / 1e6:.4f} MHz  "
                   f"display span at {self.out_rate / 1e3:.1f} kS/s  "
                   f"carrier at {iq_utc(t_on)}  -> {os.path.basename(path)}")

    def _writes_span(self):
        """Span mode: write the resampled samples due so far, as _writes does at the receiver rate. Returns log lines."""
        rec = self.rec
        max_n = None if rec["manual"] else int(IQ_MAX_S * self.out_rate)
        stop_o = None if self.stop_abs is None else int(math.ceil((self.stop_abs - self.base) / self.step))
        end = self.o_buf.total
        if stop_o is not None:
            end = min(end, stop_o)
        if max_n is not None:
            end = min(end, rec["wpos"] + (max_n - rec["n"]))
        lo = max(rec["wpos"], self.o_buf.total - self.o_buf.size, 0)
        hi = end
        if hi > lo:
            rec["lost"] += lo - rec["wpos"]
            data = self.o_buf.read(lo, hi - lo)
            if data is not None:
                buf = np.empty((hi - lo, 2), dtype="<f4")
                buf[:, 0] = data.real
                buf[:, 1] = data.imag
                rec["f"].write(buf.tobytes())
                rec["n"] += hi - lo
                rec["wpos"] = hi
                db = rec["n"] * 8
                rec["f"].seek(4)
                rec["f"].write(struct.pack("<I", 36 + db))
                rec["f"].seek(40)
                rec["f"].write(struct.pack("<I", db))
                rec["f"].seek(0, 2)
        if max_n is not None and rec["n"] >= max_n:
            self.rearm = True
            return self._finish("reached maximum length")
        if stop_o is not None and rec["wpos"] >= stop_o:
            return self._finish("span back at background")
        return []

    def _frame(self, Pi, fc, now, out):
        """One FFT frame: update the averaged spectrum, the statistic and the start and stop decisions.
        fc is the frame centre as a ring sample index."""
        if self.ema is None:
            self.ema = Pi.astype(np.float64)
        else:
            self.ema += self.alpha * (Pi - self.ema)
        self.n_frames += 1
        e = 10.0 * np.log10(self.ema + 1e-30)
        S = float(e.max() - np.median(e))
        if self.s_floor is None:
            self.s_floor = S
        excess = S - self.s_floor
        if self.rec is not None:
            if excess < IQ_OFF_DB:
                if self.stop_abs is None:
                    self.stop_abs = fc + int(self.post_s * self.rate)
            else:
                self.stop_abs = None
            return
        if self.n_frames * self.hop < IQ_WARM_S * self.rate:
            self._track_floor(S)
            return
        if self.rearm and excess < IQ_OFF_DB:
            self.rearm = False
        if self.rearm or excess <= IQ_ON_DB:
            self.on_start, self.on_run = None, 0
            if excess < IQ_OFF_DB:
                self._track_floor(S)
            return
        if self.on_start is None:
            self.on_start = fc
        self.on_run += self.hop
        if self.on_run >= IQ_ON_MIN_S * self.rate:
            self._open(self.on_start, now, out)
            self.on_start, self.on_run = None, 0

    def _track_floor(self, S):
        self.n_floor += 1
        a = max((self.hop / self.rate) / IQ_FLOOR_TAU_S, 1.0 / self.n_floor)
        self.s_floor += a * (S - self.s_floor)

    def _wall(self, idx, now):
        w = self.ring.wall_at(idx, self.rate)
        return w if w is not None else now - (self.pos - idx) / self.rate

    def _open(self, onset, now, out, manual=False):
        """Start a recording with its pre-roll: IQ_PRE_S before the onset, as far as the buffer holds it.
        A manual recording (Rec IQ) starts at the onset with no pre-roll."""
        if self.span_on:
            return self._open_span(onset, now, out, manual)
        oldest = self.base + max(0, self.pre.total - self.pre.size)
        start = max(onset if manual else onset - self.pre_n, oldest)
        t_start = self._wall(start, now)
        t_on = self._wall(onset, now)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(t_start))
        base = os.path.join(self.outdir, f"iq_{stamp}_{self.tune_hz / 1e3:.0f}kHz")
        path = base + ".wav"
        f = open(path, "wb")
        f.write(wav_float_header(self.rate, 0))
        self.rec = {"f": f, "path": path, "base": base, "wpos": start, "n": 0, "lost": 0,
                    "t_start": t_start, "t_onset": t_on, "manual": manual}
        tag = " (Rec IQ)" if manual else ""
        out.append(f"{iq_utc(t_start)} UTC  IQ recording started{tag}  {self.tune_hz / 1e6:.4f} MHz  "
                   f"carrier at {iq_utc(t_on)}  -> {os.path.basename(path)}")

    def _writes(self):
        """Write the samples due so far: up to the newest sample, or to the stop point. Returns log lines."""
        rec = self.rec
        if rec is None:
            return []
        if rec.get("span"):
            return self._writes_span()
        max_n = None if rec.get("manual") else int(IQ_MAX_S * self.rate)     # Rec IQ: no length limit
        end = self.pos
        if self.stop_abs is not None:
            end = min(end, self.stop_abs)
        if max_n is not None:
            end = min(end, rec["wpos"] + (max_n - rec["n"]))
        lo = max(rec["wpos"] - self.base, self.pre.total - self.pre.size, 0)
        hi = end - self.base
        if hi > lo:
            rec["lost"] += lo - (rec["wpos"] - self.base)
            data = self.pre.read(lo, hi - lo)
            buf = np.empty((hi - lo, 2), dtype="<f4")
            buf[:, 0] = data.real
            buf[:, 1] = data.imag
            rec["f"].write(buf.tobytes())
            rec["n"] += hi - lo
            rec["wpos"] = self.base + hi
            db = rec["n"] * 8
            rec["f"].seek(4)
            rec["f"].write(struct.pack("<I", 36 + db))
            rec["f"].seek(40)
            rec["f"].write(struct.pack("<I", db))
            rec["f"].seek(0, 2)
        if max_n is not None and rec["n"] >= max_n:
            self.rearm = True
            return self._finish("reached maximum length")
        if self.stop_abs is not None and rec["wpos"] >= self.stop_abs:
            return self._finish("span back at background")
        return []

    def _finish(self, reason):
        rec = self.rec
        self.rec = None
        self.stop_abs = None
        rec["f"].close()
        t_end = self._wall(self._rec_full_index(rec), time.time())
        info = {
            "file": os.path.basename(rec["path"]),
            "format": "WAV, 2 channels, 32-bit IEEE float; left = I, right = Q (complex baseband)",
            "sample_rate_hz": rec.get("rate", self.rate),
            "tune_hz": self.tune_hz,
            "started_by": "Rec IQ button" if rec.get("manual") else "signal trigger",
            "display_span_resampled": bool(rec.get("span")),
            "centre_offset_hz": rec.get("centre_off"),
            "window_lo_hz": self.tune_hz + self.lo_off,
            "window_hi_hz": self.tune_hz + self.hi_off,
            "start_utc": iq_utc(rec["t_start"], iso=True),
            "carrier_onset_utc": iq_utc(rec["t_onset"], iso=True),
            "end_utc": iq_utc(t_end, iso=True),
            "samples": rec["n"],
            "seconds": rec["n"] / rec.get("rate", self.rate),
            "samples_lost": rec["lost"],
            "ended_by": reason,
            "trigger": {"on_db": IQ_ON_DB, "off_db": IQ_OFF_DB, "on_min_s": IQ_ON_MIN_S,
                        "pre_roll_s": self.pre_s, "post_s": self.post_s, "max_s": IQ_MAX_S},
        }
        try:
            with open(rec["base"] + "_info.json", "w") as f:
                json.dump(info, f, indent=2)
        except OSError:
            pass
        lost = f", {rec['lost']} samples lost" if rec["lost"] else ""
        return [f"{iq_utc(t_end)} UTC  IQ recording stopped ({reason})  {rec['n'] / rec.get('rate', self.rate):.2f} s  "
                f"{os.path.basename(rec['path'])}{lost}"]


# ---- Audio recording: same trigger as the IQ recorder, but the file holds the demodulated audio

AUD_RATE = 48000                 # output sample rate, samples/s

AUD_HALF_HZ = 10000.0            # channel is 20 kHz wide, centred on the carrier

AUD_TAPS = 255                   # channel low-pass taps at the receiver rate

AUD_HPF_HZ = 300.0               # 4th-order Butterworth high-pass on the audio: nothing of the signal lies below 300 Hz

AUD_HPF_SOS = ssig.butter(4, AUD_HPF_HZ, btype="highpass", fs=AUD_RATE, output="sos")

AUD_FULL_SCALE_HZ = 16000.0      # 16-bit file: +/-16 kHz deviation is full scale


def wav_pcm16_header(rate, data_bytes):
    """44-byte WAV header: mono, 16-bit PCM."""
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + data_bytes, b"WAVE", b"fmt ",
                       16, 1, 1, rate, rate * 2, 2, 16, b"data", data_bytes)


class AudioRecorder(IqRecorder):
    """Same trigger, pre-roll and stop rules as IqRecorder. The receiver's IQ is demodulated continuously: the
    carrier is followed by a numerically controlled oscillator, a 20 kHz channel is low-pass filtered and
    decimated to AUD_RATE, and the FM discriminator and a 20 Hz high-pass give the audio. Only the audio is
    written, as a mono 16-bit WAV, with no de-emphasis."""

    def __init__(self, ring, rate, outdir, listen=False, audio_s=None, pre_s=IQ_PRE_S, post_s=IQ_POST_S):
        self.dec = int(round(rate / AUD_RATE))
        self.lpf = ssig.firwin(AUD_TAPS, AUD_HALF_HZ, fs=rate)
        self.manual = False              # Rec button: record continuously, ignoring the signal trigger
        self.listen = listen             # demodulate only: no file is written (FSK16 mode)
        self.audio_s = audio_s           # audio kept in the pre-roll buffer, seconds (default: pre-roll plus 3 s)
        super().__init__(ring, rate, outdir, pre_s=pre_s, post_s=post_s)

    def restart(self, reason):
        lines = super().restart(reason)
        self.iq_done = 0                                         # IQ samples in self.pre already demodulated
        self.zi = np.zeros(AUD_TAPS - 1, dtype=np.complex128)    # channel filter state
        self.hpf_zi = np.zeros((AUD_HPF_SOS.shape[0], 2))
        self.nco_hz = 0.0                                        # channel centre, Hz from the tuning frequency
        self.nco_ph = 0.0
        self.peak_hz = None                                      # carrier estimate, set while the carrier is on
        self.last = None                                         # previous decimated sample, for the discriminator
        keep_s = self.audio_s if self.audio_s is not None else self.pre_s + 3.0
        self.a_pre = RingBuffer(int(keep_s * AUD_RATE) + 1)      # audio pre-roll, samples
        return lines

    def _frame(self, Pi, fc, now, out):
        super()._frame(Pi, fc, now, out)
        if self.manual:
            self.stop_abs = None         # Rec: no signal-based stop point
            if self.rec is None:
                self._open(fc, now, out, manual=True)
        if self.ema is None or self.s_floor is None or self.mask is None:
            return
        e = 10.0 * np.log10(self.ema + 1e-30)
        if float(e.max() - np.median(e)) - self.s_floor <= IQ_ON_DB:
            return
        k = int(np.argmax(self.ema))
        frac = 0.0
        if 0 < k < len(self.ema) - 1:                            # parabolic refinement of the peak bin
            a, b, c = self.ema[k - 1], self.ema[k], self.ema[k + 1]
            den = a - 2.0 * b + c
            if den != 0:
                frac = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        df = float(self.freqs[1] - self.freqs[0])
        self.peak_hz = float(self.freqs[self.mask][k] + frac * df)

    def _a_index(self, abs_idx):
        """Audio sample index of a ring sample index."""
        return max(0, int((abs_idx - self.base) // self.dec))

    def _demod_new(self):
        """Demodulate the IQ samples received since the last call and push the audio to the pre-roll."""
        n_new = self.pre.total - self.iq_done
        if n_new <= 0:
            return
        x = self.pre.read(self.iq_done, n_new)
        if x is None:
            return
        if self.peak_hz is not None:
            self.nco_hz = self.peak_hz
        dphi = 2.0 * math.pi * self.nco_hz / self.rate
        th = self.nco_ph + dphi * np.arange(n_new)
        self.nco_ph = float((self.nco_ph + dphi * n_new) % (2.0 * math.pi))
        m = x.astype(np.complex128) * np.exp(-1j * th)
        z, self.zi = ssig.lfilter(self.lpf, [1.0], m, zi=self.zi)
        start = (-self.iq_done) % self.dec                       # keep every dec-th IQ sample, counted from restart
        zd = z[start::self.dec]
        self.iq_done += n_new
        if zd.size == 0:
            return
        scale = AUD_RATE / (2.0 * math.pi)
        if self.last is None:
            f = np.angle(zd[1:] * np.conj(zd[:-1])) * scale
            f = np.concatenate([[0.0], f])                       # first kept sample has no predecessor
        else:
            zz = np.concatenate([[self.last], zd])
            f = np.angle(zz[1:] * np.conj(zz[:-1])) * scale
        self.last = zd[-1]
        y, self.hpf_zi = ssig.sosfilt(AUD_HPF_SOS, f, zi=self.hpf_zi)
        self.a_pre.push(y.astype(np.complex64))

    def _writes(self):
        self._demod_new()
        return self._write_audio()

    def _open(self, onset, now, out, manual=False):
        """Start a recording with AUD pre-roll: IQ_PRE_S before the onset, as far as the buffer holds it.
        A manual recording (Rec button) starts at the onset with no pre-roll."""
        if self.listen:
            return
        j_on = self._a_index(onset)
        j_pre = 0 if manual else int(self.pre_s * AUD_RATE)
        oldest = max(0, self.a_pre.total - self.a_pre.size)
        start = max(j_on - j_pre, oldest)
        t_start = self._wall(self.base + start * self.dec, now)
        t_on = self._wall(onset, now)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(t_start))
        base = os.path.join(self.outdir, f"audio_{stamp}_{self.tune_hz / 1e3:.0f}kHz")
        path = base + ".wav"
        f = open(path, "wb")
        f.write(wav_pcm16_header(AUD_RATE, 0))
        self.rec = {"f": f, "path": path, "base": base, "wpos": start, "n": 0, "lost": 0,
                    "t_start": t_start, "t_onset": t_on, "manual": manual}
        out.append(f"{iq_utc(t_start)} UTC  audio recording started  {self.tune_hz / 1e6:.4f} MHz  "
                   f"carrier at {iq_utc(t_on)}  -> {os.path.basename(path)}")

    def set_manual(self, on):
        """Rec button. On: a recording starts now and runs until Rec is turned off, whatever the signal does.
        Off: the audio up to now is written and the recording closed. Returns log lines."""
        if on:
            self.manual = True
            return []
        lines = self.drain()             # everything received up to the click, while Rec still holds the file open
        self.manual = False
        self._demod_new()
        lines += self._write_audio()
        if self.rec is not None:
            lines += self._finish("Rec off")
        return lines

    def _write_audio(self):
        """Write the audio due so far: up to the newest sample, or to the stop point. Returns log lines."""
        rec = self.rec
        if rec is None:
            return []
        max_n = int(IQ_MAX_S * AUD_RATE)
        stop_a = None if self.stop_abs is None else self._a_index(self.stop_abs)
        end = self.a_pre.total
        if stop_a is not None:
            end = min(end, stop_a)
        end = min(end, rec["wpos"] + (max_n - rec["n"]))
        lo = max(rec["wpos"], self.a_pre.total - self.a_pre.size, 0)
        hi = end
        if hi > lo:
            rec["lost"] += lo - rec["wpos"]
            data = self.a_pre.read(lo, hi - lo)
            if data is not None:
                pcm = np.round(np.clip(data.real / AUD_FULL_SCALE_HZ, -1.0, 1.0) * 32767).astype("<i2")
                rec["f"].write(pcm.tobytes())
                rec["n"] += hi - lo
                rec["wpos"] = hi
                db = rec["n"] * 2
                rec["f"].seek(4)
                rec["f"].write(struct.pack("<I", 36 + db))
                rec["f"].seek(40)
                rec["f"].write(struct.pack("<I", db))
                rec["f"].seek(0, 2)
        if rec["n"] >= max_n:
            self.rearm = True
            return self._finish("reached maximum length")
        if stop_a is not None and rec["wpos"] >= stop_a:
            return self._finish("span back at background")
        return []

    def _finish(self, reason):
        rec = self.rec
        self.rec = None
        self.stop_abs = None
        rec["f"].close()
        t_end = self._wall(self.base + rec["wpos"] * self.dec, time.time())
        info = {
            "file": os.path.basename(rec["path"]),
            "format": f"WAV, mono, 16-bit PCM; full scale = +/-{AUD_FULL_SCALE_HZ / 1e3:g} kHz deviation of the demodulated FM",            
            "sample_rate_hz": AUD_RATE,
            "tune_hz": self.tune_hz,
            "carrier_hz_from_tuning": self.peak_hz,
            "channel": "20 kHz centred on the carrier (FIR low-pass at +/-10 kHz), decimated from the receiver rate",
            "de_emphasis": "none",
            "audio_highpass_hz": AUD_HPF_HZ,
            "full_scale_deviation_hz": AUD_FULL_SCALE_HZ,
            "started_by": "Rec button" if rec["manual"] else "signal trigger",
            "start_utc": iq_utc(rec["t_start"], iso=True),
            "carrier_onset_utc": iq_utc(rec["t_onset"], iso=True),
            "end_utc": iq_utc(t_end, iso=True),
            "samples": rec["n"],
            "seconds": rec["n"] / AUD_RATE,
            "samples_lost": rec["lost"],
            "ended_by": reason,
            "trigger": {"on_db": IQ_ON_DB, "off_db": IQ_OFF_DB, "on_min_s": IQ_ON_MIN_S,
                        "pre_roll_s": self.pre_s, "post_s": self.post_s, "max_s": IQ_MAX_S},
        }
        try:
            with open(rec["base"] + "_info.json", "w") as f:
                json.dump(info, f, indent=2)
        except OSError:
            pass
        lost = f", {rec['lost']} samples lost" if rec["lost"] else ""
        return [f"{iq_utc(t_end)} UTC  audio recording stopped ({reason})  {rec['n'] / AUD_RATE:.2f} s  "
                f"{os.path.basename(rec['path'])}{lost}"]
