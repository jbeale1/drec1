"""FSK16-128 monitor: watches the receiver's FM audio for the opening sweep of each frame, decodes the frame
that follows it, and reports it with the PC clock time of the sweep start. Nothing here imports Qt."""

import queue
import threading
import time
from datetime import datetime, timezone

import numpy as np
import scipy.signal as ssig

from drec1.dsp.record import AUD_RATE, AudioRecorder
from drec1.fsk16 import core as F

FSK_SPAN_KHZ = 20.0            # the FM channel: 20 kHz centred on the carrier
SWEEP_THRESH = 0.12            # normalised correlation with the sweep that counts as a detection
SWEEP_HOLD_S = 0.2             # a peak is accepted once this long has passed without a higher one
AUDIO_KEEP_S = 12.0            # audio kept for the frame that follows a sweep
LEVEL_NOISE_S = 1.0            # background noise is measured over this much IQ just before each sweep
LEVEL_NPERSEG = 4096           # Welch segment length for the channel power

CHIRP = F.make_chirp()
CHIRP_NORM = float(np.sqrt(np.sum(CHIRP * CHIRP)))
HOLD_N = int(round(SWEEP_HOLD_S * AUD_RATE))


class SweepDetector:
    """Streaming search for the opening sweep. feed() takes audio in blocks of any size and returns the
    sweeps accepted by that call, as (start sample, correlation). Sample indices count from `start`.
    The correlation is normalised by the audio energy under the sweep, so the threshold does not depend
    on the audio level. A sweep is accepted when its peak has been followed by HOLD_N samples without a
    higher value; the next sweep can start only after the frame that follows it."""

    def __init__(self, start=0, thresh=SWEEP_THRESH):
        self.thresh = thresh
        self.n = start                                  # samples fed so far
        self.eval_to = start                            # first sweep start not yet evaluated
        self.buf = np.zeros(0)                          # audio from eval_to on
        self.search_from = start                        # no sweep may start before this
        self.pk = np.zeros(0, dtype=np.int64)           # candidate starts at or above thresh, not yet accepted
        self.pv = np.zeros(0)                           # their correlations

    def feed(self, x):
        x = np.asarray(x)
        if np.iscomplexobj(x):
            x = x.real
        x = x.astype(np.float64, copy=False)
        self.n += len(x)
        self.buf = np.concatenate([self.buf, x])
        m = len(self.buf) - F.CHIRP_N + 1
        if m <= 0:
            return []
        c = ssig.correlate(self.buf, CHIRP, mode="valid", method="fft")
        e = np.concatenate([[0.0], np.cumsum(self.buf * self.buf)])
        win = e[F.CHIRP_N:F.CHIRP_N + m] - e[:m]
        rho = np.abs(c) / (np.sqrt(np.maximum(win, 1e-30)) * CHIRP_NORM)
        p0 = self.eval_to
        ok = np.nonzero(rho >= self.thresh)[0]
        ok = ok[p0 + ok >= self.search_from]
        self.pk = np.concatenate([self.pk, (p0 + ok).astype(np.int64)])
        self.pv = np.concatenate([self.pv, rho[ok]])
        self.eval_to = p0 + m
        self.buf = self.buf[m:]
        # Accept the strongest candidate once HOLD_N samples after it have been evaluated, then
        # forbid any sweep before its frame ends and take the next strongest. Candidates below the
        # threshold are never kept, so they cannot change which candidate is the strongest.
        hits = []
        while len(self.pk):
            j = int(np.argmax(self.pv))
            k = int(self.pk[j])
            if self.eval_to - 1 - k < HOLD_N:
                break
            hits.append((k, float(self.pv[j])))
            self.search_from = k + F.FRAME_N
            keep = self.pk >= self.search_from
            self.pk, self.pv = self.pk[keep], self.pv[keep]
        return hits


def channel_db(iq, rate):
    """Mean power of complex IQ inside the FSK16 channel (the span centred on the carrier), in dB relative
    to full scale. The same measure is used for the signal and for the background, so their ratio is the
    SNR in the channel."""
    f, P = ssig.welch(iq, fs=rate, nperseg=min(LEVEL_NPERSEG, len(iq)), return_onesided=False, detrend=False)
    band = np.abs(f) <= FSK_SPAN_KHZ * 500.0
    return float(10 * np.log10(np.sum(P[band]) * (f[1] - f[0]) + 1e-20))


def noise_db(iq, rate):
    """Background power in the FSK16 channel, dB relative to full scale. It is the median over short blocks,
    so a carrier keyed part-way through the window does not raise it."""
    n = min(LEVEL_NPERSEG, len(iq))
    k = len(iq) // n
    blocks = np.asarray(iq[:k * n]).reshape(k, n)
    P = np.abs(np.fft.fft(blocks, axis=1)) ** 2 / float(n * n)     # per-bin power; the bins sum to the block power
    band = np.abs(np.fft.fftfreq(n, 1.0 / rate)) <= FSK_SPAN_KHZ * 500.0
    return float(10 * np.log10(np.median(P[:, band].sum(axis=1)) + 1e-20))


def raw_bit_errors(E, V):
    """Coded bits before correction: the strongest tone of each symbol, read as hard bits, that disagree
    with the frame the Viterbi decoder produced. Out of F.N_CODED."""
    m = np.argmax(E, axis=1)
    hard = (m[:, None] >> (F.N_BITS - 1 - np.arange(F.N_BITS))) & 1
    c = np.empty(F.N_CODED, dtype=np.int64)
    c[F.PERM] = hard.reshape(-1)
    return int(np.sum(c != F.conv_encode(F.int_to_bits(V))))


def decode_frame(x):
    """FRAME_N audio samples starting at a sweep -> the frame fields, the CRC flag and the preamble SNR."""
    x = np.asarray(x)
    if np.iscomplexobj(x):
        x = x.real
    x = x.astype(np.float64, copy=False)
    E_pre = F.symbol_energies(x, F.CHIRP_N, F.N_PRE)
    E = F.symbol_energies(x, F.CHIRP_N + F.N_PRE * F.SPS, F.N_DATA)
    V, _ = F.decode_energies(E)
    fr = F.parse_frame(V)
    fr["raw_errors"] = raw_bit_errors(E, V)
    rows = np.arange(F.N_PRE)
    known = np.asarray(F.PREAMBLE)
    off = np.ones_like(E_pre, dtype=bool)
    off[rows, known] = False
    sig = E_pre[rows, known].mean()
    noise = E_pre[off].mean()
    fr["pre_snr_db"] = float(10 * np.log10(max(sig / noise - 1, 1e-9)))
    return fr


def sweep_time(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M:%S.%f")[:-3]


def _dbfs(v):
    return "n/a" if v is None or v != v else f"{v:.1f} dBFS"


def _secs(v):
    """Interval since the previous detected frame start; '-' for the first frame of a run."""
    return "-" if v is None or v != v else f"{v:.3f} s"


def fsk_line(rec):
    """Decodes-pane line, also the FSK16.TXT line for a frame whose CRC passed."""
    head = f"{sweep_time(rec['t'])} UTC  {rec['mhz']:.4f} MHz  FSK16 "
    if rec.get("error"):
        return head + f"decode error: {rec['error']}"
    tail = (f"  interval {_secs(rec.get('interval_s'))}"
            f"  {FSK_SPAN_KHZ:g} kHz signal {_dbfs(rec.get('sig_db'))}  noise {_dbfs(rec.get('noise_db'))}"
            f"  bit errors {rec['raw_errors']}/{F.N_CODED}"
            f"  preamble SNR {rec['pre_snr_db']:+.1f} dB  sweep {rec['rho']:.2f}")
    if not rec["crc_ok"]:
        return head + "CRC failed" + tail
    if rec["type"] == F.TYPE_CALL:
        body = f"CALL {rec['call']}  status {rec['status']}  text {rec['text']!r}"
    elif rec["type"] == F.TYPE_TEXT:
        body = f"TEXT {rec['text']!r}"
    elif rec["type"] == F.TYPE_REF:
        body = f"REF hash 0x{rec['hash']:04X}  text {rec['text']!r}"
    else:
        body = "reserved frame type"
    return head + body + tail


class FskMonitor:
    """FSK16 mode: the receiver's FM audio, from the recorder's demodulator run listen-only, searched
    continuously for sweeps. Each frame is decoded in a worker thread; process() returns the finished
    frames and any messages."""

    def __init__(self, ring, rate):
        self.ring = ring                                 # the IQ ring, for the levels
        self.rate = rate
        self.aud = AudioRecorder(ring, rate, None, listen=True, audio_s=AUDIO_KEEP_S)
        self.results = queue.Queue()
        self.a_pre = None
        self.det = None
        self.pending = []
        self.last_iq = None                              # IQ index of the previous frame start, this run only

    def retarget(self, tune_hz, lo_off, hi_off):
        return self.aud.retarget(tune_hz, lo_off, hi_off)

    def close(self):
        return self.aud.close()

    def _reset(self, a):
        self.a_pre = a
        self.det = SweepDetector(start=a.total)
        self.pending = []
        self.last_iq = None

    def process(self, now=None):
        now = time.time() if now is None else now
        msgs = self.aud.process(now)
        a = self.aud.a_pre
        if a is not self.a_pre:                          # the demodulator restarted: search afresh
            self._reset(a)
        if self.det.n < a.total:
            x = a.read(self.det.n, a.total - self.det.n)
            if x is None:
                msgs.append("FSK16: audio overrun, searching again")
                self._reset(a)
            else:
                for s, rho in self.det.feed(x.real):
                    t = self.aud._wall(self.aud.base + s * self.aud.dec, now)
                    self.pending.append((s, rho, t))
        still = []
        for s, rho, t in self.pending:
            if a.total >= s + F.FRAME_N:
                x = a.read(s, F.FRAME_N)
                if x is None:
                    msgs.append("FSK16: a sweep was lost to audio overrun")
                else:
                    sig_db, noise_db = self._levels(s)
                    # interval from the previous detected frame start, counted in IQ samples
                    i_start = self.aud.base + s * self.aud.dec
                    interval = (i_start - self.last_iq) / self.rate if self.last_iq is not None else float("nan")
                    self.last_iq = i_start
                    threading.Thread(target=self._decode,
                                     args=(x, rho, t, self.aud.tune_hz / 1e6, sig_db, noise_db, interval),
                                     daemon=True).start()
            else:
                still.append((s, rho, t))
        self.pending = still
        frames = []
        while True:
            try:
                frames.append(self.results.get_nowait())
            except queue.Empty:
                break
        return frames, msgs

    def _levels(self, s):
        """Signal power over the frame and background power over the LEVEL_NOISE_S before it, both in the
        FSK16 channel and in dB relative to full scale. Each is NaN if the IQ has left the ring."""
        i0 = self.aud.base + s * self.aud.dec
        n_noise = int(round(LEVEL_NOISE_S * self.rate))
        sig = self.ring.read(i0, F.FRAME_N * self.aud.dec)
        noise = self.ring.read(i0 - n_noise, n_noise)
        sig_db = channel_db(sig, self.rate) if sig is not None else float("nan")
        bg_db = noise_db(noise, self.rate) if noise is not None else float("nan")
        return sig_db, bg_db

    def _decode(self, x, rho, t, mhz, sig_db, noise_db, interval_s):
        try:
            rec = decode_frame(x)
        except Exception as e:                          # one bad frame must not stop the monitor
            rec = {"error": str(e), "crc_ok": False, "pre_snr_db": float("nan")}
        rec.update(t=t, rho=rho, mhz=mhz, sig_db=sig_db, noise_db=noise_db, interval_s=interval_s)
        self.results.put(rec)
