"""AM, FM or USB demodulation of the tuned IQ to 48 kS/s audio for the speaker, with a squelch.

The IQ ring is centred on the dial frequency, so the signal of interest sits at DC and needs no mixer.
USB keeps only the positive offsets from the dial, so the real part of the output is the audio.
This module knows nothing about the sound device: the GUI pulls blocks with pull() from its callback.
"""

import threading
from collections import deque

import numpy as np
import scipy.signal as ssig

AUD_RATE = 48000
MODE_BW_HZ = {"AM": 6000.0, "FM": 15000.0, "USB": 3000.0, "LSB": 3000.0}   # audio width of each mode
SSB_MODES = ("USB", "LSB")
USB_LOW_HZ = 300.0                                            # USB passes USB_LOW_HZ up to USB_LOW_HZ + width
USB_PRE_HZ = 7500.0                                           # channel lowpass ahead of the USB filter
USB_TAPS = 1023                                               # long enough to reject the carrier at DC
FM_DEV_HZ = 5000.0                                            # peak deviation that maps to full-scale audio
TAPS = 255
MAX_BUFFER_S = 0.3                                            # if the output falls behind, the oldest audio is dropped
SQUELCH_HANG_S = 0.3                                          # the squelch stays open this long after the level drops
USB_AGC_TARGET = 0.58                                         # USB audio rms, between AM (0.49) and FM (0.66) on noise
USB_AGC_MAX_GAIN = 1e6                                        # 120 dB: a very weak sideband must still reach the target
VU_TAU_S = 0.3                                                # the level meter's time constant
USB_AGC_ATTACK_S = 0.01
USB_AGC_RELEASE_S = 0.5
STATUS_N = 8192                                               # audio samples kept for the level readout


class Speaker:
    def __init__(self, ring, rate, mode="FM"):
        if rate % AUD_RATE:
            raise ValueError(f"speaker needs a receiver rate that is a multiple of {AUD_RATE} S/s")
        if mode not in MODE_BW_HZ:
            raise ValueError(f"unknown mode {mode!r}")
        self.ring = ring
        self.rate = rate
        self.dec = rate // AUD_RATE
        self.mode = mode
        self.volume = 1.0
        self.squelch_db = None                      # None: squelch off; else audio opens above this level (dBFS)
        self.channel_db = -200.0                    # the squelch's measure: power in the whole channel, last block (dBFS)
        self.agc = True                             # USB only: level the audio, since its raw level is tiny
        self._lock = threading.Lock()
        self.out = deque()                          # float32 blocks waiting for the output callback
        self._buffered = 0
        self._hist = np.zeros(0, dtype=np.complex128)
        self.offset_hz = 0.0                        # demodulate this far from the tuned frequency
        self._mix_cyc = 0.0                         # mixer phase, cycles: kept across calls so a change is smooth
        self._design()
        self.reset()

    def _design(self):
        if self.mode in SSB_MODES:
            self.h = ssig.firwin(TAPS, USB_PRE_HZ, fs=self.rate)
            bw = MODE_BW_HZ[self.mode]
            centre = USB_LOW_HZ + bw / 2.0
            sign = 1.0 if self.mode == "USB" else -1.0     # USB keeps the positive offsets, LSB the negative
            lp = ssig.firwin(USB_TAPS, bw / 2.0, fs=AUD_RATE)
            self.h2 = lp * np.exp(2j * np.pi * sign * centre * np.arange(USB_TAPS) / AUD_RATE)
        else:
            self.h = ssig.firwin(TAPS, MODE_BW_HZ[self.mode] / 2.0, fs=self.rate)
            self.h2 = None

    def set_mode(self, mode):
        if mode != self.mode:
            self.mode = mode
            self._design()
            self.reset()

    def reset(self):
        """Forget the stream position and filter state, e.g. after a retune or a ring overrun."""
        with self._lock:
            self.pos = None
            self._zi = np.zeros(TAPS - 1, dtype=np.complex128)
            self._zi2 = np.zeros(USB_TAPS - 1, dtype=np.complex128)
            self._prev = 0j
            self._hang = 0
            self._gain = 0.0 if self.squelch_db is not None else 1.0
            self._agc_env = 0.0
            self._agc_gain = 1.0
            self._hist = np.zeros(0, dtype=np.complex128)
            self._vu_ms = 0.0
            self.out.clear()
            self._buffered = 0

    def process(self):
        """Demodulate every whole block of IQ that has arrived since the last call."""
        total = self.ring.total
        if self.pos is None:
            self.pos = total
        if total - self.pos > self.rate:            # more than a second behind: skip ahead
            self.pos = total - self.rate // 10
        n = total - self.pos
        n -= n % self.dec                           # whole output samples only, so decimation keeps its phase
        if n <= 0:
            return
        x = self.ring.read(self.pos, n)
        if x is None:                               # overwritten before we read it
            self.pos = total
            return
        self.pos += n
        if self.offset_hz != 0.0:
            cyc = self._mix_cyc + self.offset_hz * np.arange(n) / self.rate
            self._mix_cyc = float((self._mix_cyc + self.offset_hz * n / self.rate) % 1.0)
            x = x * np.exp(-2j * np.pi * (cyc % 1.0))
        y, self._zi = ssig.lfilter(self.h, 1.0, x, zi=self._zi)
        y = y[::self.dec]
        self._hist = np.concatenate((self._hist, y))[-STATUS_N:]
        if self.h2 is not None:                     # USB: one-sided filter at the audio rate
            y, self._zi2 = ssig.lfilter(self.h2, 1.0, y, zi=self._zi2)
        audio = self._demod(y)
        if self.mode in SSB_MODES and self.agc:
            audio = self._agc(audio)
        audio = self._gate(y, audio)
        audio = np.clip(audio * self.volume, -1.0, 1.0).astype(np.float32)
        ms = float(np.mean(audio.astype(np.float64) ** 2))
        self._vu_ms += (ms - self._vu_ms) * (1.0 - np.exp(-len(audio) / (AUD_RATE * VU_TAU_S)))
        with self._lock:
            self.out.append(audio)
            self._buffered += len(audio)
            limit = int(MAX_BUFFER_S * AUD_RATE)
            while self._buffered > limit and self.out:
                excess = self._buffered - limit
                blk = self.out[0]
                if len(blk) <= excess:
                    self.out.popleft()
                    self._buffered -= len(blk)
                else:
                    self.out[0] = blk[excess:]
                    self._buffered -= excess

    def _demod(self, y):
        if self.mode == "FM":
            return self._fm(y)
        if self.mode in SSB_MODES:
            return y.real
        return self._am(y)

    def _fm(self, y):
        full = np.concatenate(([self._prev], y))
        self._prev = y[-1]
        phase = np.angle(full[1:] * np.conj(full[:-1]))
        return phase * (AUD_RATE / (2.0 * np.pi * FM_DEV_HZ))

    def _am(self, y):
        env = np.abs(y)
        mean = float(np.mean(env))
        if mean <= 0.0:
            return np.zeros(len(env))
        return (env - mean) / mean                  # 100 % modulation gives +/-1

    def _agc(self, a):
        """Level the audio: the gain follows the rms with a fast attack and slow release, and is capped."""
        n = len(a)
        rms = float(np.sqrt(np.mean(a * a))) if n else 0.0
        tau = USB_AGC_ATTACK_S if rms > self._agc_env else USB_AGC_RELEASE_S
        self._agc_env += (rms - self._agc_env) * (1.0 - np.exp(-n / (AUD_RATE * tau)))
        gain = min(USB_AGC_TARGET / max(self._agc_env, 1e-9), USB_AGC_MAX_GAIN)
        g = np.linspace(self._agc_gain, gain, n)     # gain changes ramp across the block, so no clicks
        self._agc_gain = gain
        return a * g

    def _gate(self, y, audio):
        """Squelch: audio fades out after the level has stayed below the threshold for SQUELCH_HANG_S."""
        n = len(audio)
        self.channel_db = 10.0 * np.log10(float(np.mean(np.abs(y) ** 2)) + 1e-20)
        if self.squelch_db is None:
            self._hang = 0
            target = 1.0
        else:
            if self.channel_db >= self.squelch_db:
                self._hang = int(SQUELCH_HANG_S * AUD_RATE)
            else:
                self._hang = max(0, self._hang - n)
            target = 1.0 if self._hang > 0 else 0.0
        gain = np.linspace(self._gain, target, n)   # short fade between blocks, so no clicks
        self._gain = target
        return audio * gain

    def level_db(self):
        """Smoothed rms of the audio sent to the device, in dBFS."""
        return 10.0 * np.log10(self._vu_ms + 1e-20)

    def status(self):
        """Level readout: power of the signal on each side of the dial (300 Hz to 3.3 kHz) and the AGC gain."""
        h = self._hist
        if len(h) < 1024:
            return "level: no signal data yet"
        n = len(h)
        w = np.hanning(n)
        P = np.abs(np.fft.fft(h * w)) ** 2
        f = np.fft.fftfreq(n, 1.0 / AUD_RATE)
        norm = n * float(np.sum(w * w))
        usb = (f >= USB_LOW_HZ) & (f <= USB_LOW_HZ + 3000.0)
        lsb = (f <= -USB_LOW_HZ) & (f >= -(USB_LOW_HZ + 3000.0))
        p_usb = float(np.sum(P[usb])) / norm
        p_lsb = float(np.sum(P[lsb])) / norm
        return (f"squelch measure {self.channel_db:.0f} dBFS   "
                f"above dial {10 * np.log10(p_usb + 1e-20):.0f} dBFS   "
                f"below dial {10 * np.log10(p_lsb + 1e-20):.0f} dBFS   "
                f"AGC {20 * np.log10(self._agc_gain):+.0f} dB")

    @property
    def buffered(self):
        return self._buffered

    def pull(self, frames):
        """Fill frames samples for the output callback. Silence where the buffer runs short."""
        out = np.zeros(frames, dtype=np.float32)
        i = 0
        with self._lock:
            while i < frames and self.out:
                blk = self.out[0]
                take = min(len(blk), frames - i)
                out[i:i + take] = blk[:take]
                if take == len(blk):
                    self.out.popleft()
                else:
                    self.out[0] = blk[take:]
                self._buffered -= take
                i += take
        return out
