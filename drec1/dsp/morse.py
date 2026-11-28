"""CW and FM keyed-tone decoders: Morse keying of a carrier, or of a 400 Hz FM tone on its sidebands."""

import itertools
import math
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np
import scipy.special as sspec


# ---- CW decoder: Morse on/off keying of the strongest carrier in the display window ----

CW_SPAN_KHZ = 3.0               # display width when CW mode is entered, centred on the tuning

CW_N = 2048                     # FFT size for the carrier search and the band power

CW_HOP_S = 0.005                # one band-power sample every 5 ms

CW_AVG_S = 0.5                  # averaging time of the spectrum used to find the carrier (tracks drift)

CW_BAND_HALF_HZ = 150.0         # carrier power is summed over this half-width (signal is about 100 Hz wide)

CW_SMOOTH_FRAMES = 3            # frames averaged in linear power before the level is measured

CW_RESEL_FRAMES = 5             # how often the carrier bin is re-chosen (5 frames = 25 ms)

CW_MIN_SEP_DB = 6.0            # threshold is never closer than half this above the key-up level

CW_HYST_DB = 1.5                # hysteresis around the key threshold

CW_HIST_S = 30.0                # key-up level history (noise floor)

CW_LEVEL_S = 3.0               # recent level history (key-down level), so each transmission sets its own threshold

CW_QUEUE_S = 5.0                # frames kept until a threshold exists

CW_TX_END_S = 2.5               # this much key-up ends a transmission

CW_MIN_ON_S = 0.035             # shorter key-down blips are treated as noise (dit at 22 wpm is 55 ms)

CW_TRACE_S = 10.0               # comb level history kept for the FM level plot

CW_WPM_MIN = 8.0

CW_WPM_MAX = 22.0

CW_MIN_CHARS = 3                # a transmission needs this many recognised characters to be logged

CW_CODE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.",
    "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.",
    "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-", "U": "..-",
    "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-", "5": ".....",
    "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "/": "-..-.", "=": "-...-",
}

CW_TEXT = {code: ch for ch, code in CW_CODE.items()}


def cw_estimate_unit(ons, offs):
    """Dit length in seconds that best fits the key-down durations (1 or 3 dits) and the key-up
    durations (1, 3 or 7 dits), searched over CW_WPM_MIN to CW_WPM_MAX."""
    on = np.asarray(ons, dtype=np.float64)
    off = np.asarray(offs, dtype=np.float64)
    best_e, best_u = np.inf, None
    for wpm in np.arange(CW_WPM_MIN, CW_WPM_MAX + 1e-9, 0.1):
        u = 1.2 / wpm
        e = float(np.min([np.log(on / u) ** 2, np.log(on / (3 * u)) ** 2], axis=0).sum())
        if off.size:
            e += float(np.min([np.log(off / u) ** 2, np.log(off / (3 * u)) ** 2,
                               np.log(off / (7 * u)) ** 2], axis=0).sum())
        if e < best_e:
            best_e, best_u = e, u
    return best_u


def cw_decode(segs, unit):
    """segs: [is_key_down, seconds] in time order. Returns (text, recognised character count).
    A dit is under 2 units and a dah is over. Key-up under 2 units stays within a character,
    2 to 5 units ends a character, 5 units or more is a word space. Unknown codes show as #."""
    out, sym = [], ""
    for on, d in segs:
        if on:
            sym += "." if d < 2 * unit else "-"
            continue
        if d < 2 * unit:
            continue
        if sym:
            out.append(CW_TEXT.get(sym, "#"))
            sym = ""
        if d >= 5 * unit:
            out.append(" ")
    if sym:
        out.append(CW_TEXT.get(sym, "#"))
    text = " ".join("".join(out).split())
    return text, sum(1 for c in text if c not in " #")


def cw_line(rec):
    stamp = time.strftime("%H:%M:%S", time.gmtime(rec["wall"]))
    return (f"{stamp} UTC  {rec['mhz']:.4f} MHz  CW {rec['wpm']:.1f} wpm  {rec['text']}  "
            f"raw {rec['raw']:+.1f} dB  SNR {rec['snr']:+.1f} dB  {rec['dur']:.1f} s")


_TX_IDS = itertools.count(1)                     # transmission numbers, unique across decoders

STREAM_UNIT_GUESS_S = 0.1                        # dit length used before a transmission has an estimate (12 wpm)


class CwDecoder:
    """CW decoder for the strongest on/off-keyed carrier in a display window. Band power around
    the carrier is sampled every CW_HOP_S. Key-down runs are grouped into transmissions, and each
    transmission is decoded when it ends. Raw level is the mean key-down band power in dB
    (uncalibrated); SNR is that above the key-up level."""

    STREAM_CHARS = False                             # True: characters are emitted as they complete
    REJECT_FRAC = None                               # key-down elements further than this from ideal are dropped
    TURNON_MASK_S = None                             # s after a carrier turns on in which no element is kept (strong signals)
    FFT_N = CW_N                                     # FFT length (a subclass may use another)

    def __init__(self, ring, rate):
        self.ring = ring
        self.rate = rate
        self.nfft = self.FFT_N
        self.hop = max(1, int(round(CW_HOP_S * rate)))
        self.win = np.hanning(self.nfft).astype(np.float32)
        self.wnorm = float(np.sum(self.win.astype(np.float64) ** 2))
        self.freqs = np.fft.fftshift(np.fft.fftfreq(self.nfft, 1.0 / rate))
        self.a_avg = self.hop / (CW_AVG_S * rate)
        self.hist_len = int(CW_HIST_S * rate / self.hop)
        self.recent_len = int(CW_LEVEL_S * rate / self.hop)
        self.queue_len = int(CW_QUEUE_S * rate / self.hop)
        self.trace_len = int(CW_TRACE_S * rate / self.hop)
        self.win_mask = np.ones(self.nfft, dtype=bool)
        self.tune_hz = 0
        self.reset()

    def set_window(self, tune_hz, lo_off, hi_off):
        """Search window in Hz offsets from tuning. Any change restarts the decoder."""
        self.tune_hz = int(tune_hz)
        self.win_mask = (self.freqs >= lo_off) & (self.freqs <= hi_off)
        self.reset()

    def reset(self):
        self.pos = None                                  # next ring sample to read
        self.avg = None                                  # time-averaged power, for the carrier search
        self.frame_n = 0
        self.fc = None                                   # carrier offset from tuning, Hz
        self.band = None                                 # bins summed for the carrier power
        self.hist = deque(maxlen=self.hist_len)          # band level, dB, for the noise floor
        self.aux_hist = deque(maxlen=self.hist_len)      # second feature in dB over 30 s
        self.aux_recent = deque(maxlen=self.recent_len)  # second feature in dB (FM carrier), for the fit
        self.recent = deque(maxlen=self.recent_len)      # band level, dB, for the key-down level
        self.sm = deque(maxlen=CW_SMOOTH_FRAMES)         # recent band powers, for smoothing
        self.trace = deque(maxlen=self.trace_len)        # (centre, level dB, threshold dB, key-up dB, key down)
        self.queue = deque(maxlen=self.queue_len)        # (centre sample, level) awaiting decisions
        self.thr = None                                  # key-down threshold, dB (None until keying is seen)
        self.noise_db = None                             # key-up level, dB
        self.run_on = False                              # state of the run being accumulated
        self.run_n = 0
        self.run_t0 = 0
        self.run_pow = 0.0
        self.closed = []                                 # finished runs since the last transmission
        self.events = []                                 # char and drop events for process() to return
        self.tx_id = None                                # number of the transmission being accumulated
        self.tx_chars = 0                                # characters already emitted for it
        self.stream_unit = None                          # dit length from the last streamed estimate, s
        self.gap_fired = False                           # the open key-up gap has been checked for a character
        self.tx_spec = None                              # key-down spectrum summed over the transmission (FM)
        self.tx_spec_n = 0
        self.aux_floor_db = None                         # 10th percentile of the carrier level, dB (turn-on mask)
        self.carrier_on = None                           # centre sample of the carrier's turn-on, or None
        self.carrier_peak = -math.inf                    # peak comb level in the turn-on window, dB
        self.carrier_mask = None                         # mask length for this turn-on, s (0: none); None until decided
        self.carrier_below = 0                           # frames in a row with the carrier below its level
        self.pre_levels = []                             # comb levels in the carrier-only preamble (strong signals)
        self.pre_done = False                            # the preamble has ended
        self.last_turnon = None                          # (turn-on centre, mask s) of the last decided turn-on

    def process(self, now=None):
        """Measure new frames and return the transmissions that ended since the last call."""
        ring, hop = self.ring, self.hop
        total = ring.total
        now = time.time() if now is None else now
        n = self.nfft
        if total < n:
            return []
        if self.pos is None or total - self.pos > ring.size - n:
            self.pos = total - n
        avail = total - self.pos
        if avail < n:
            return []
        k = min((avail - n) // hop + 1, 200)
        seg = ring.read(self.pos, (k - 1) * hop + n)
        if seg is None:
            self.pos = None
            return []
        base = self.pos
        self.pos += k * hop
        frames = np.lib.stride_tricks.sliding_window_view(seg, n)[::hop] * self.win
        X = np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)
        P = X.real * X.real + X.imag * X.imag
        for i in range(k):
            self._frame(P[i], base + i * hop + n // 2)
        out = self._drain(total, now)
        if self.events:
            out = self.events + out
            self.events = []
        return out

    def _frame(self, Pi, center):
        self.frame_n += 1
        if self.avg is None:
            self.avg = Pi.astype(np.float64)
        else:
            self.avg += self.a_avg * (Pi - self.avg)
        if self.fc is None or self.frame_n % CW_RESEL_FRAMES == 0:   # a carrier that appears is picked up within a few frames
            idx = int(np.argmax(np.where(self.win_mask, self.avg, -np.inf)))
            self.fc = self._refine_peak(idx)
            self._set_bands()
        self.sm.append(self._power(Pi))
        env = sum(self.sm) / len(self.sm)
        lev = 10.0 * math.log10(env + 1e-30)
        self.hist.append(lev)
        self.recent.append(lev)
        aux = self._aux(Pi)                              # appended before the fit so the histories match
        aux_db = 10.0 * math.log10(aux + 1e-30)
        self.aux_recent.append(aux_db)
        self.aux_hist.append(aux_db)
        if self.TURNON_MASK_S is not None:
            self._track_carrier(center, lev, aux_db)
        if self.frame_n % 20 == 0 and len(self.hist) >= 200:
            self._fit_levels()
        self.queue.append((center, env, aux))

    def _track_carrier(self, center, lev, aux_db):
        """Turn-on mask (FM only). The turn-on starts at the first frame whose carrier level is FM_CARRIER_ON_DB
        above its floor. Once the window has passed, its peak comb level decides the mask for that turn-on."""
        if self.aux_floor_db is None:
            return
        above = aux_db > self.aux_floor_db + FM_CARRIER_ON_DB
        if self.carrier_on is None:
            if above:
                self.carrier_on = center
                self.carrier_peak = lev
                self.carrier_mask = None
                self.carrier_below = 0
                self.pre_levels, self.pre_done = [], False
            return
        if not above:
            self.carrier_below += 1
            if self.carrier_below * self.hop / self.rate >= FM_CARRIER_OFF_S:
                self.carrier_on, self.carrier_mask, self.carrier_below = None, None, 0
                self.pre_levels, self.pre_done = [], False
            return
        self.carrier_below = 0
        self._track_preamble(center, lev)
        if self.carrier_mask is not None:
            return
        if center < self.carrier_on + self.TURNON_MASK_S * self.rate:
            self.carrier_peak = max(self.carrier_peak, lev)
        elif self.noise_db is not None:
            self._decide_carrier_mask()

    def _track_preamble(self, center, lev):
        """Carrier-only comb level after the turn-on window and before the first key down. For a strong
        signal this is the key-up level, which the noise-only history cannot give."""
        if self.pre_done or center < self.carrier_on + self.TURNON_MASK_S * self.rate:
            return
        if len(self.pre_levels) >= FM_PRE_MIN_FRAMES:
            if lev > float(np.median(self.pre_levels)) + FM_PRE_JUMP_DB:
                self.pre_done = True
                return
        self.pre_levels.append(lev)
        if len(self.pre_levels) >= FM_PRE_MAX_FRAMES:
            self.pre_done = True

    def _preamble(self):
        """(median, sd) in dB of the carrier-only preamble, if the signal is strong, else None."""
        if self.carrier_on is None or self.noise_db is None or len(self.pre_levels) < FM_PRE_MIN_FRAMES:
            return None
        p = np.asarray(self.pre_levels, dtype=np.float64)
        p0 = float(np.median(p))
        if p0 - self.noise_db < FM_TURNON_MASK_DB:
            return None
        return p0, max(float(p.std()), 0.5)

    def _decide_carrier_mask(self):
        strong = self.noise_db is not None and self.carrier_peak - self.noise_db >= FM_TURNON_MASK_DB
        self.carrier_mask = self.TURNON_MASK_S if strong else 0.0
        self.last_turnon = (self.carrier_on, self.carrier_mask)

    def _fit_levels(self):
        """Key-up level (10th percentile of 30 s) and key-down threshold (halfway from there to the
        90th percentile of the last 3 s)."""
        lo = float(np.percentile(np.asarray(self.hist), 10))
        hi = float(np.percentile(np.asarray(self.recent), 90))
        self.noise_db = lo
        self.thr = lo + 0.5 * max(hi - lo, 2.0 * CW_MIN_SEP_DB)

    def _carrier_fine(self):
        """Carrier offset from tuning used for the transmission's frequency. The base decoder has
        only the peak bin, refined in _refine_peak."""
        return self.fc

    def _refine_peak(self, k):
        """Carrier offset from tuning, Hz: the peak bin of the averaged spectrum, refined to a fraction
        of a bin by a parabola through the dB values of that bin and its two neighbours."""
        if 0 < k < self.nfft - 1:
            y = 10.0 * np.log10(self.avg[k - 1:k + 2] + 1e-30)
            den = float(y[0] - 2.0 * y[1] + y[2])
            if den < 0.0:
                df = float(self.freqs[k + 1] - self.freqs[k])
                return float(self.freqs[k]) + 0.5 * float(y[0] - y[2]) / den * df
        return float(self.freqs[k])

    def _set_bands(self):
        """Bins that make up the level, for the current carrier."""
        self.band = np.flatnonzero(np.abs(self.freqs - self.fc) <= CW_BAND_HALF_HZ)

    def _power(self, Pi):
        """Linear power of one frame in the bins from _set_bands, normalised by the window."""
        return float(np.sum(Pi[self.band])) / self.wnorm

    def _aux(self, Pi):
        """Second feature of one frame, linear power. The base decoder has none."""
        return 0.0

    def _closed_segs(self, closed, open_s=0.0):
        """Key runs as [key down, seconds] segments. Runs too short to be elements become key up,
        and neighbours of the same state merge. open_s adds a key-up run still in progress, and the
        leading key-up is dropped. Returns (segs, t_first): t_first is the centre sample of the first
        element."""
        segs, t_first = [], None
        for on, n, t0, _ in closed:
            d = n * self.hop / self.rate
            if on and d < CW_MIN_ON_S:
                on = False
            if on and t_first is None:
                t_first = t0
            if segs and segs[-1][0] == on:
                segs[-1][1] += d
            else:
                segs.append([on, d])
        if open_s > 0.0:
            if segs and not segs[-1][0]:
                segs[-1][1] += open_s
            else:
                segs.append([False, open_s])
        while segs and not segs[0][0]:
            segs.pop(0)
        return segs, t_first

    def _turnon(self, segs, t_first, final):
        """Apply the turn-on mask (TURNON_MASK_S, FM only). The window runs from the carrier's turn-on; elements
        that start in it are removed when the turn-on was strong. The anchor is kept after the carrier drops, so
        the final decode of a transmission uses the same mask as its streamed characters. While the mask is
        undecided, returns None and the caller waits (streaming). Returns (segs, t_first, masked)."""
        if self.TURNON_MASK_S is None:
            return segs, t_first, []
        if self.carrier_on is not None:
            if self.carrier_mask is None:
                if not final:
                    return None
                self._decide_carrier_mask()
            anchor = (self.carrier_on, self.carrier_mask)
        else:
            anchor = self.last_turnon
        if anchor is None or anchor[1] <= 0.0:
            return segs, t_first, []
        on, mask = anchor
        first_s = max(0.0, (t_first - on) / self.rate)
        segs, lead, masked = cw_mask_turnon(segs, mask, first_s)
        return segs, t_first + lead * self.rate, masked

    def _stream(self, open_s=0.0):
        """Emit the characters of the current transmission that are complete (STREAM_CHARS only). A
        character is complete once a key-up gap of two dits or more follows it. The dit length is
        re-estimated from the transmission so far, so an early character can still change at the end."""
        segs, t_first = self._closed_segs(self.closed, open_s)
        if t_first is None:
            return
        held = self._turnon(segs, t_first, final=False)
        if held is None:
            return
        segs, t_first, _ = held
        ons = [d for on, d in segs if on]
        if not ons:
            return
        offs = [d for on, d in segs if not on]
        unit = cw_estimate_unit(ons, offs)
        self.stream_unit = unit
        chars = cw_char_times(segs, unit, final=False)
        for ch, t0, t1 in chars[self.tx_chars:]:
            self.events.append({"kind": "char", "tx": self.tx_id, "ch": ch,
                                "sample": t_first + 0.5 * (t0 + t1) * self.rate})
        self.tx_chars = max(self.tx_chars, len(chars))

    def _drain(self, total, now):
        """Decide key-down or key-up for queued frames once a threshold exists. Returns finished
        transmissions. Frames queued before the threshold are decided retroactively."""
        out = []
        while self.thr is not None and self.queue:
            center, env, _ = self.queue.popleft()
            env_db = 10.0 * math.log10(env + 1e-30)
            on = self.run_on
            if on and env_db < self.thr - CW_HYST_DB:
                on = False
            elif not on and env_db > self.thr + CW_HYST_DB:
                on = True
            self.trace.append((center, env_db, self.thr, self.noise_db, on,
                               self.thr - CW_HYST_DB, self.thr + CW_HYST_DB))
            rec = self._step(center, env, on, total, now)
            if rec is not None:
                out.append(rec)
        return out

    def _step(self, center, env, on, total, now):
        """Add one decided frame to the current run. Returns a finished transmission or None."""
        if on != self.run_on:
            if self.run_n:
                self.closed.append((self.run_on, self.run_n, self.run_t0, self.run_pow))
                if self.run_on:
                    if self.tx_id is None:
                        self.tx_id = next(_TX_IDS)
                elif self.STREAM_CHARS and self.tx_id is not None:
                    self._stream()                   # a key-up run has closed: a character may be complete
            self.run_on, self.run_n, self.run_pow = on, 0, 0.0
            self.gap_fired = False
        if self.run_n == 0:
            self.run_t0 = center
        self.run_n += 1
        self.run_pow += env
        if self.run_on:
            return None
        gap_s = self.run_n * self.hop / self.rate
        if (self.STREAM_CHARS and not self.gap_fired and self.tx_id is not None
                and gap_s >= 2.0 * (self.stream_unit or STREAM_UNIT_GUESS_S)):
            self.gap_fired = True                    # the key-up gap is already two dits: the character is complete
            self._stream(open_s=gap_s)
        if gap_s < CW_TX_END_S:
            return None
        rec = None
        if any(r[0] for r in self.closed):
            rec = self._finish(total, now)
            if rec is None and self.tx_chars:
                self.events.append({"kind": "drop", "tx": self.tx_id})
        self.closed = []
        self.tx_id, self.tx_chars, self.stream_unit = None, 0, None
        self.tx_spec, self.tx_spec_n = None, 0
        return rec

    def _wall_of(self, t_sample, total, now):
        """Wall-clock time of an absolute sample: from the USB push that delivered it, when the ring has
        push records, otherwise from the time of this call."""
        w = self.ring.wall_at(t_sample, self.rate) if hasattr(self.ring, "wall_at") else None
        return w if w is not None else now - (total - t_sample) / self.rate

    def _finish(self, total, now):
        segs, t_first = self._closed_segs(self.closed)
        while segs and not segs[-1][0]:
            segs.pop()
        if t_first is None:
            return None
        segs, t_first, masked = self._turnon(segs, t_first, final=True)
        on_pow, on_n = 0.0, 0
        for on, n, _, pw in self.closed:
            if on and n * self.hop / self.rate >= CW_MIN_ON_S:
                on_pow += pw
                on_n += n
        ons = [d for on, d in segs if on]
        if not ons or t_first is None:
            return None
        offs = [d for on, d in segs if not on]
        unit = cw_estimate_unit(ons, offs)
        c = 0.0
        for _ in range(3):                           # classes depend on the unit, and the unit on the classes
            c, unit = cw_fit_timing(segs, unit)
        dropped = []
        if self.REJECT_FRAC is not None:
            segs, lead, dropped = cw_drop_outliers(segs, unit, self.REJECT_FRAC)
            if dropped:
                t_first += lead * self.rate          # the first element is now the first one kept
                for _ in range(3):
                    c, unit = cw_fit_timing(segs, unit)
        text, n_chars = cw_decode(segs, unit)
        if n_chars < CW_MIN_CHARS:
            return None
        raw = 10.0 * math.log10(on_pow / on_n + 1e-30)
        return {"wall": self._wall_of(t_first, total, now) + c,
                "mhz": (self.tune_hz + self._carrier_fine()) / 1e6,
                "wpm": 1.2 / unit,
                "text": text,
                "raw": raw,
                "snr": raw - self.noise_db,
                "dur": sum(d for _, d in segs),
                "unit": unit,
                "segs": segs,
                "t_first": t_first,
                "char_t": cw_char_times(segs, unit),
                "kind": "tx", "tx": self.tx_id,
                "dropped": dropped, "masked": masked}


# ---- FM keyed-tone decoder: Morse sent as a 400 Hz FM tone, read from the carrier's sidebands

FM_TONE_HZ = 400.0                               # modulating tone: sidebands sit at carrier +/- 400 Hz x k

FM_BETA = 6.25                                   # modulation index: 2.5 kHz deviation / 400 Hz tone

FM_KS = [k for k in range(-7, 8) if k != 0]      # lines used; lines 9 to 11 are staircase images, so stop at 7

FM_W = sspec.jv(np.asarray(FM_KS, dtype=np.float64), FM_BETA) ** 2   # Bessel line powers

FM_W = FM_W / FM_W.sum()                         # matched weights, summing to 1

FM_N = 4096                                      # FFT length: 47 Hz bins, enough to separate lines 400 Hz apart

FM_SIDE_HALF_HZ = 60.0                           # each sideband line is summed over this half-width

FM_SEGMENTER = "viterbi"                         # "viterbi" (two-state HMM) or "hysteresis" (threshold)

FM_SWITCH_P = 0.05                               # per-frame chance of a key change (about 100 ms runs at 5 ms frames)

FM_LAG_S = 0.3                                   # frames this old are committed; newer frames can still change

FM_LAG_FRAMES = int(round(FM_LAG_S / CW_HOP_S))

FM_FEATURE = "carrier3"                           # "carrier3": OFF/UP/DOWN states from comb and carrier; "comb"; "diff"

FM_MIN_SEP_DB = 4.0                             # least key-down/key-up separation accepted by the level fit

FM_HOLD_FRAMES = int(10.0 / CW_HOP_S)           # frames held (up to 10 s) until the levels exist

FM_SMOOTH_FRAMES = 1                             # frames averaged before the level; 1 keeps the edges sharp

FM_REJECT_FRAC = 0.2                             # a key-down element this far from its ideal length (dit 1, dah 3 units) is noise

FM_TURNON_MASK_S = 0.25                         # no element is kept this long after a carrier turns on (turn-on chirp)

FM_TURNON_MASK_DB = 20.0                        # the mask applies only if the peak comb level in that window is this far above key up

FM_CARRIER_ON_DB = 10.0                         # carrier is on when its band level is this far above its 10th-percentile floor

FM_CARRIER_OFF_S = 0.2                          # carrier is off after this long below that level

FM_PRE_FLOOR_DB = 10.0                          # strong signal: fit only levels this far above the noise (drops pre-carrier noise)

FM_PRE_JUMP_DB = 10.0                           # the carrier-only preamble ends when the comb rises this far above its median

FM_PRE_MIN_FRAMES = 20                          # preamble frames needed before it is used (0.1 s)

FM_PRE_MAX_FRAMES = 400                         # preamble frames kept at most (2 s)

FM_PRE_BOOT_DB = 10.0                           # before any key down: threshold this far above the preamble


def cw_char_times(segs, unit, final=True):
    """Start and end of each decoded character, in seconds from the start of segs, as (char, t0, t1).
    With final=False a character still open at the end of segs is left out: it is not yet complete."""
    out, sym, t0, t1 = [], "", 0.0, 0.0
    t = 0.0
    for on, d in segs:
        r = d / unit
        if on:
            if not sym:
                t0 = t
            sym += "." if r < 2 else "-"
            t1 = t + d
        elif r >= 2 and sym:                          # letter or word gap ends the character
            out.append((CW_TEXT.get(sym, "#"), t0, t1))
            sym = ""
        t += d
    if final and sym:
        out.append((CW_TEXT.get(sym, "#"), t0, t1))
    return out


def cw_mask_turnon(segs, mask_s, first_s=0.0):
    """Remove the key-down elements that start within mask_s of the carrier's turn-on: the turn-on chirp of
    a strong carrier. first_s is the time from the turn-on to the first element in segs. Each removed element
    becomes key up, and neighbouring key-up runs merge. Leading key up is stripped. Returns (segs, lead,
    masked): lead is the time removed from the start, and masked lists the removed lengths in seconds."""
    start, flags = first_s, []
    for on, d in segs:
        flags.append(bool(on) and start < mask_s)
        start += d
    masked = [d for (_, d), m in zip(segs, flags) if m]
    out = []
    for (on, d), m in zip(segs, flags):
        on = bool(on) and not m
        if out and out[-1][0] == on:
            out[-1][1] += d
        else:
            out.append([on, d])
    lead = 0.0
    while out and not out[0][0]:
        lead += out[0][1]
        out.pop(0)
    return out, lead, masked


def cw_drop_outliers(segs, unit, frac):
    """Remove key-down elements whose length is more than frac away from ideal (dit 1 unit, dah 3 units).
    The key-up runs either side of a removed element become one run. Leading key-up is stripped, and its
    time, with the removed leading elements, is returned as lead. Returns (segs, lead, dropped), where
    dropped lists the lengths in seconds of the removed elements."""
    segs = [[on, d] for on, d in segs]
    lead, dropped = 0.0, []
    while True:
        bad = None
        for i, (on, d) in enumerate(segs):
            if on:
                ideal = 1.0 if d / unit < 2 else 3.0
                if abs(d / unit - ideal) > frac * ideal:
                    bad = i
                    break
        if bad is None:
            break
        dropped.append(segs[bad][1])
        if bad == 0:
            lead += segs[0][1]
            del segs[0]
        elif bad + 1 < len(segs):
            segs[bad - 1][1] += segs[bad + 1][1]
            del segs[bad:bad + 2]
        else:
            del segs[bad]
        while segs and not segs[0][0]:
            lead += segs[0][1]
            del segs[0]
    return segs, lead, dropped


def cw_fit_timing(segs, unit):
    """Least-squares fit of a transmission's start time and dit length to a perfect keyer. Each run is
    classed at the given unit (key down: dit or dah; key up: within a character, letter gap or word
    gap), and its ideal length is 1, 3, 1, 3 or 7 units. The start of each run, measured from the start
    of segs, is fitted as c + unit * S, where S is its ideal start in units. Returns (c, unit): c is the
    offset in seconds of the fitted start from the start of segs."""
    if len(segs) < 3:
        return 0.0, unit
    measured = np.concatenate([[0.0], np.cumsum([d for _, d in segs])[:-1]])
    ideal = []
    for on, d in segs:
        r = d / unit
        if on:
            ideal.append(1.0 if r < 2 else 3.0)
        elif r < 2:
            ideal.append(1.0)
        elif r < 5:
            ideal.append(3.0)
        else:
            ideal.append(7.0)
    S = np.concatenate([[0.0], np.cumsum(ideal)[:-1]])
    A = np.column_stack([np.ones(len(S)), S])
    (c, u), _, _, _ = np.linalg.lstsq(A, measured, rcond=None)
    return float(c), float(u)


def cw_timing(segs, unit):
    """Timing of a transmission against ideal Morse at the fitted speed. Returns (chars, on_dev, off_dev).
    chars: (character, ms from its nearest decision boundary), smallest over its elements and the gap
    after it; a word space is ("/", None). The boundaries are 2 units (dit/dah, intra/letter gap) and
    5 units (letter/word gap). on_dev and off_dev: relative deviation of each key-down and key-up
    duration from its ideal (dit 1, dah 3, gaps 1, 3, 7 units)."""
    chars, sym, cmarg = [], "", []
    on_dev, off_dev = [], []
    for on, d in segs:
        r = d / unit
        if on:
            ideal = 1.0 if r < 2 else 3.0
            on_dev.append((r - ideal) / ideal)
            cmarg.append(abs(r - 2.0))
            sym += "." if r < 2 else "-"
            continue
        if r < 2:
            off_dev.append(r - 1.0)
            cmarg.append(abs(r - 2.0))
            continue
        if r < 5:
            off_dev.append((r - 3.0) / 3.0)
            cmarg.append(min(abs(r - 2.0), abs(r - 5.0)))
            word = False
        else:
            off_dev.append((r - 7.0) / 7.0)
            cmarg.append(abs(r - 5.0))
            word = True
        if sym:
            chars.append((CW_TEXT.get(sym, "#"), min(cmarg) * unit * 1000.0))
        if word:
            chars.append(("/", None))
        sym, cmarg = "", []
    if sym:
        chars.append((CW_TEXT.get(sym, "#"), min(cmarg) * unit * 1000.0))
    return chars, on_dev, off_dev


def fm_lines(rec):
    """One log line for an FM transmission: date and time to the millisecond, the decode, the timing
    summary, then the closest boundary margin of each character as data (ms)."""
    stamp = datetime.fromtimestamp(rec["wall"], timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    chars, on_dev, off_dev = cw_timing(rec["segs"], rec["unit"])

    def rms(v):
        return 100.0 * math.sqrt(sum(x * x for x in v) / len(v)) if v else float("nan")

    ms = [m for _, m in chars if m is not None]
    closest = min(ms) if ms else float("nan")
    per_char = "  ".join(ch if m is None else f"{ch}:{m:.0f}" for ch, m in chars)
    if rec.get("masked"):
        per_char += "  masked " + ", ".join(f"{d * 1e3:.0f} ms" for d in rec["masked"])
    if rec.get("dropped"):
        per_char += "  dropped " + ", ".join(f"{d * 1e3:.0f} ms" for d in rec["dropped"])
    line = (f"{stamp} UTC  {rec['mhz']:.6f} MHz  FM {rec['wpm']:.1f} wpm  {rec['text']}  "
            f"raw {rec['raw']:+.1f} dB  SNR {rec['snr']:+.1f} dB  {rec['dur']:.1f} s  "
            f"timing on +/-{rms(on_dev):.0f}% gap +/-{rms(off_dev):.0f}%  closest {closest:.0f} ms  "
            f"{per_char}")
    return [line]


def fm_gauss(x, mu, s):
    """Gaussian log-likelihood (up to a constant) of each value."""
    return -0.5 * ((np.asarray(x, dtype=np.float64) - mu) / s) ** 2 - math.log(s)


def fm_loglik(x_db, mu0, s0, mu1, s1):
    """Log-likelihood of each level under key up (column 0) and key down (column 1)."""
    e = np.empty((len(x_db), 2))
    e[:, 0] = fm_gauss(x_db, mu0, s0)
    e[:, 1] = fm_gauss(x_db, mu1, s1)
    return e


def fm_trans2(p_sw):
    """Log transition matrix for key up (0) and key down (1)."""
    lstay, lsw = math.log(1.0 - p_sw), math.log(p_sw)
    return np.array([[lstay, lsw], [lsw, lstay]])


def fm_trans3(p_sw):
    """Log transition matrix for OFF (0, no carrier), UP (1, carrier, tone off) and DOWN (2, carrier,
    tone on). The carrier is on in UP and DOWN, so OFF connects only to UP."""
    lstay, lsw = math.log(1.0 - p_sw), math.log(p_sw)
    bad = -1e9
    return np.array([[lstay, lsw, bad],
                     [0.5 * lsw, lstay, 0.5 * lsw],
                     [bad, lsw, lstay]])


# Carry the last committed state across the 2-state and 3-state models, which alternate as the carrier levels are refitted
FM_PREV_2_FROM_3 = {0: 0, 1: 0, 2: 1}     # OFF, UP -> key up; DOWN -> key down

FM_PREV_3_FROM_2 = {0: 1, 1: 2}           # key up -> UP (carrier on); key down -> DOWN


def fm_viterbi(e, trans, prev):
    """Most likely state for each frame, given log-emissions e (frames by states) and a log transition
    matrix. prev is the state before the first frame."""
    T, K = e.shape
    delta = trans[prev] + e[0]
    back = np.zeros((T, K), dtype=np.int64)
    for t in range(1, T):
        cand = delta[:, None] + trans
        back[t] = np.argmax(cand, axis=0)
        delta = np.max(cand, axis=0) + e[t]
    path = np.zeros(T, dtype=np.int64)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


class FmDecoder(CwDecoder):
    """Keyed-tone decoder for FM transmissions. The carrier is located as in CwDecoder. The level is
    the Bessel-weighted power of the sideband lines at carrier +/- 400 Hz x k: tone on gives the lines,
    tone off gives the carrier alone. Key state comes from a two-state Viterbi pass over the frame
    levels (FM_SEGMENTER = "viterbi"), or from the threshold of CwDecoder ("hysteresis"). Runs, timing
    and Morse decoding are shared with CwDecoder."""

    STREAM_CHARS = True
    REJECT_FRAC = FM_REJECT_FRAC
    TURNON_MASK_S = FM_TURNON_MASK_S
    FFT_N = FM_N

    def reset(self):
        super().reset()
        self.sm = deque(maxlen=FM_SMOOTH_FRAMES)
        self.mu = None           # (key-up mean, key-down mean, key-up sd, key-down sd), dB; None until seen
        self.vit = []            # (centre, linear power) frames not yet committed
        self.prev = 0            # state of the last committed frame
        self.prev_model = 2      # model that produced self.prev: 2 (key up/down) or 3 (OFF/UP/DOWN)
        self.aux_mu = None       # carrier dB: (OFF mean, OFF sd, UP mean, UP sd, DOWN mean, DOWN sd) or None
        self.spec_q = {}         # frame centre -> (first bin, spectrum slice), until the frame is committed
        self.spec_half = int(FM_SPEC_HALF_HZ / float(self.freqs[1] - self.freqs[0]))

    def _fit_levels(self):
        if len(self.aux_hist) >= 200:
            self.aux_floor_db = float(np.percentile(np.asarray(self.aux_hist), 10))
        if FM_SEGMENTER == "hysteresis":
            super()._fit_levels()
            self.mu = None
            return
        self.noise_db = float(np.percentile(np.asarray(self.hist), 10))
        r = np.asarray(self.recent, dtype=np.float64)
        if FM_FEATURE == "diff":                     # key down is high: comb minus carrier
            r = r - np.asarray(self.aux_recent, dtype=np.float64)
        pre = self._preamble()                       # strong signal: carrier-only level, sd, or None
        rf = r if pre is None else r[r > self.noise_db + FM_PRE_FLOOR_DB]
        if rf.size < 20:
            rf = r
        m0, m1 = np.percentile(rf, [10.0, 90.0])
        for _ in range(10):                          # 1-D two-means on the last 3 s of levels above the noise
            low_f = np.abs(rf - m0) <= np.abs(rf - m1)
            if not low_f.any() or low_f.all():
                break
            n0, n1 = float(rf[low_f].mean()), float(rf[~low_f].mean())
            if n0 == m0 and n1 == m1:
                break
            m0, m1 = n0, n1
        low_f = np.abs(rf - m0) <= np.abs(rf - m1)
        if not low_f.any() or low_f.all() or m1 - m0 < FM_MIN_SEP_DB or (~low_f).mean() < 0.05:
            if pre is None:
                return                               # no keying in this window: keep the last valid levels
            p0, p_sd = pre                           # strong, no key down yet: key up at the preamble level
            self.mu = (p0, p0 + 2.0 * FM_PRE_BOOT_DB, p_sd, max(p_sd, 3.0))
            self.thr = p0 + FM_PRE_BOOT_DB
            self.aux_mu = None
            return
        low = np.abs(r - m0) <= np.abs(r - m1)       # full window, for the carrier classes below
        s0 = max(float(rf[low_f].std()), 0.5)
        s1 = max(float(rf[~low_f].std()), 0.5)
        self.mu = (m0, m1, s0, s1)
        self.thr = 0.5 * (m0 + m1)
        self.aux_mu = None
        if FM_FEATURE == "carrier3" and len(self.aux_hist) >= 200:
            hc = np.asarray(self.hist, dtype=np.float64)
            hq = np.asarray(self.aux_hist, dtype=np.float64)
            cl = hq[hc < 0.5 * (m0 + m1)]                # carrier where the comb is key up: OFF and UP
            if cl.size >= 50:
                c0, c1 = np.percentile(cl, [10.0, 90.0])
                for _ in range(10):
                    lo_c = np.abs(cl - c0) <= np.abs(cl - c1)
                    if not lo_c.any() or lo_c.all():
                        break
                    n0, n1 = float(cl[lo_c].mean()), float(cl[~lo_c].mean())
                    if n0 == c0 and n1 == c1:
                        break
                    c0, c1 = n0, n1
                lo_c = np.abs(cl - c0) <= np.abs(cl - c1)
                if lo_c.any() and (~lo_c).any() and float(cl[~lo_c].mean() - cl[lo_c].mean()) >= 6.0:
                    off_mu = float(cl[lo_c].mean())
                    off_sd = max(float(cl[lo_c].std()), 0.5)
                    q = np.asarray(self.aux_recent, dtype=np.float64)
                    up = low & (q > off_mu + 8.0)
                    dn = ~low
                    if up.sum() >= 5 and dn.sum() >= 5:
                        self.aux_mu = (off_mu, off_sd,
                                       float(q[up].mean()), max(float(q[up].std()), 0.5),
                                       float(q[dn].mean()), max(float(q[dn].std()), 0.5))

    def _drain(self, total, now):
        if FM_SEGMENTER == "hysteresis":
            return super()._drain(total, now)
        out = []
        while self.queue:
            self.vit.append(self.queue.popleft())
        if self.mu is None and len(self.vit) < FM_HOLD_FRAMES:
            return out                               # no levels yet: hold the frames, decide them later
        n_commit = len(self.vit) - FM_LAG_FRAMES
        if n_commit <= 0:
            return out
        comb = [10.0 * math.log10(env + 1e-30) for _, env, _ in self.vit]
        nd = float("nan") if self.noise_db is None else self.noise_db
        three = FM_FEATURE == "carrier3" and self.aux_mu is not None
        model = 3 if three else 2
        prev = self._prev_state(model)
        if self.mu is None:                          # held too long without levels: call it key up
            x = comb
            path = np.zeros(len(x), dtype=np.int64)
            mu0 = mu1 = mid = float("nan")
            down = 1
        elif three:
            mu0, mu1, s0, s1 = self.mu
            x = comb
            off_mu, off_sd, up_mu, up_sd, dn_mu, dn_sd = self.aux_mu
            c = [10.0 * math.log10(aux + 1e-30) for _, _, aux in self.vit]
            lk0 = fm_gauss(comb, mu0, s0)            # OFF and UP both key up in the comb
            lk1 = fm_gauss(comb, mu1, s1)
            e = np.empty((len(comb), 3))
            e[:, 0] = lk0 + fm_gauss(c, off_mu, off_sd)
            e[:, 1] = lk0 + fm_gauss(c, up_mu, up_sd)
            e[:, 2] = lk1 + fm_gauss(c, dn_mu, dn_sd)
            path = fm_viterbi(e, fm_trans3(FM_SWITCH_P), prev)
            mid = 0.5 * (mu0 + mu1)
            down = 2
        else:
            mu0, mu1, s0, s1 = self.mu
            x = self._features()
            path = fm_viterbi(fm_loglik(x, mu0, s0, mu1, s1), fm_trans2(FM_SWITCH_P), prev)
            mid = 0.5 * (mu0 + mu1)
            down = 1
        for i in range(n_commit):
            center, env, _ = self.vit[i]
            state = int(path[i])
            on = state == down
            if on:
                self._add_spec(center)
            self.trace.append((center, x[i], mid, nd, on, mu0, mu1))
            self.prev = state
            self.prev_model = model
            rec = self._step(center, env, on, total, now)
            if rec is not None:
                out.append(rec)
        del self.vit[:n_commit]
        return out

    def _prev_state(self, model):
        """Last committed state, expressed in the model about to run."""
        if self.prev_model == model:
            return self.prev
        return FM_PREV_3_FROM_2[self.prev] if model == 3 else FM_PREV_2_FROM_3[self.prev]

    def _features(self):
        """Level of each queued frame in dB, key down high: the comb level, or comb minus carrier."""
        if FM_FEATURE == "diff":
            return [10.0 * math.log10(env + 1e-30) - 10.0 * math.log10(aux + 1e-30)
                    for _, env, aux in self.vit]
        return [10.0 * math.log10(env + 1e-30) for _, env, _ in self.vit]

    def _frame(self, Pi, center):
        super()._frame(Pi, center)
        k0 = int(np.argmin(np.abs(self.freqs - self.fc)))
        lo, hi = max(0, k0 - self.spec_half), min(self.nfft, k0 + self.spec_half + 1)
        self.spec_q[center] = (lo, Pi[lo:hi].astype(np.float64))

    def _add_spec(self, center):
        """Add a key-down frame's spectrum slice to the transmission's key-down average."""
        e = self.spec_q.pop(center, None)
        if e is None:
            return
        lo, sl = e
        if self.tx_spec is None:
            self.tx_spec = np.zeros(self.nfft)
        self.tx_spec[lo:lo + sl.size] += sl
        self.tx_spec_n += 1

    def _carrier_fine(self):
        if self.tx_spec is None or self.tx_spec_n < 20:
            return self.fc
        fine = fm_fine_carrier(self.tx_spec / self.tx_spec_n, self.fc, self.freqs)
        return self.fc if fine is None else fine

    def _set_bands(self):
        idx, wts = [], []
        for k, w in zip(FM_KS, FM_W):
            b = np.flatnonzero(np.abs(self.freqs - (self.fc + FM_TONE_HZ * k)) <= FM_SIDE_HALF_HZ)
            idx.append(b)
            wts.append(np.full(b.size, w))
        self.band = np.concatenate(idx)
        self.band_w = np.concatenate(wts)
        self.cband = np.flatnonzero(np.abs(self.freqs - self.fc) <= FM_SIDE_HALF_HZ)

    def _power(self, Pi):
        return float(np.dot(Pi[self.band], self.band_w)) / self.wnorm

    def _aux(self, Pi):
        return float(np.sum(Pi[self.cband])) / self.wnorm


FM_PEAK_SEARCH_HZ = 120.0                        # a sideband peak is searched this far either side of fc +/- 400 Hz x k

FM_SPEC_HALF_HZ = 3300.0                         # spectrum kept per frame, this far either side of the carrier


def fm_fine_carrier(P, fc, freqs):
    """Carrier offset from tuning, Hz, from the sideband lines of a key-down average spectrum P. The
    lines sit at fc +/- 400 Hz x k, so the midpoint of each symmetric pair estimates fc whatever the tone
    frequency. Each peak is refined by a parabola in dB, and the pair midpoints are averaged with weight
    of the weaker line's power. Returns None if no pair was found."""
    df = float(freqs[1] - freqs[0])
    est, wts = [], []
    for k in FM_KS:
        if k <= 0:
            continue
        found = []
        for sgn in (1, -1):
            c = fc + sgn * FM_TONE_HZ * k
            idx = np.flatnonzero(np.abs(freqs - c) <= FM_PEAK_SEARCH_HZ)
            if idx.size < 3:
                break
            j = int(idx[int(np.argmax(P[idx]))])
            if j <= 0 or j >= P.size - 1:
                break
            y0, y1, y2 = 10.0 * np.log10(P[j - 1:j + 2] + 1e-30)
            den = float(y0 - 2.0 * y1 + y2)
            if den >= 0.0:
                break
            found.append((float(freqs[j]) + 0.5 * float(y0 - y2) / den * df, float(P[j])))
        if len(found) == 2:
            est.append(0.5 * (found[0][0] + found[1][0]))
            wts.append(min(found[0][1], found[1][1]))
    if not est:
        return None
    return float(np.average(est, weights=wts))
