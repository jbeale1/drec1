"""FT8/FT4 decoding: writes one slot to WAV, runs WSJT-X jt9, and parses its output."""

import os
import re
import subprocess
import time
import wave

import numpy as np
import scipy.fft as sfft

from drec1.ft8.messages import sending_call, sending_grid


# Decoding: one mode at a time, via WSJT-X's jt9
FT8_AUDIO_RATE = 12_000

FT8_AUDIO_CENTER = 2100.0                       # centre of the 200-4000 Hz decode band

FT8_AUDIO_MAX_SPAN = 3800.0                     # widest displayed range that can be decoded

MODES = {
    # slot_s: transmit cycle; tone_bw: occupied bandwidth of one signal; jt9: decoder arguments;
    # dial_mhz: normal calling frequency; lo/hi: display window (kHz) selected with the mode
    "FT8": {"slot_s": 15.0, "tone_bw": 50.0, "jt9": ["-8", "-d", "3", "-f", "2100"],
            "dial_mhz": 14.074, "lo": 14074.0, "hi": 14077.0},
    "FT4": {"slot_s": 7.5, "tone_bw": 90.0, "jt9": ["-5", "-d", "3", "-f", "2100", "-p", "7.5"],
            "dial_mhz": 14.080, "lo": 14080.0, "hi": 14083.0},
}

DECODE_RE = re.compile(r"^\s*(?:\d{6}\s+)?(-?\d+)\s+(-?\d+\.\d+)\s+(\d+(?:\.\d+)?)\s+~\s+(.*\S)\s*$")

ANN_RE = re.compile(r"^(.*?)((?:\s+\?)?(?:\s+a\d+)?)\s*$")   # message, then optional jt9 tag


def make_wav(z, rate, disp_off, span_hz, path, audio_len):
    """Demodulate the displayed band to 12 kHz USB-style audio and write a mono WAV of audio_len samples.

    z must hold exactly one slot of complex samples. The displayed band is centred
    on 2100 Hz audio, clipped to 3.8 kHz, so audio freq = 2100 + (RF offset - display centre).
    """
    n_in = z.size
    X = sfft.fft(z, workers=-1)
    m = min(span_hz, FT8_AUDIO_MAX_SPAN)
    a_lo = FT8_AUDIO_CENTER - m / 2
    a_hi = FT8_AUDIO_CENTER + m / 2
    M = audio_len
    b = np.arange(int(np.ceil(a_lo * M / FT8_AUDIO_RATE)),
                  int(np.floor(a_hi * M / FT8_AUDIO_RATE)) + 1)
    a = b * FT8_AUDIO_RATE / M
    off = disp_off + (a - FT8_AUDIO_CENTER)                 # RF offset from tuning, Hz
    k = np.round(off * n_in / rate).astype(np.int64) % n_in
    Y = np.zeros(M, dtype=np.complex64)
    Y[b] = X[k] * np.complex64(M / n_in)
    r = sfft.ifft(Y, workers=-1).real.astype(np.float64)
    peak = float(np.max(np.abs(r)))
    if peak <= 0:
        raise ValueError("no signal energy in decode band")
    pcm = (r / peak * 0.5 * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FT8_AUDIO_RATE)
        w.writeframes(pcm.tobytes())


def format_all_line(slot_time, dial_hz, snr, dt, audio_hz, msg, mode):
    """One ALL.TXT line in WSJT-X's layout (verify column widths against a real ALL.TXT)."""
    ts = time.strftime("%y%m%d_%H%M%S", time.gmtime(slot_time))
    return (f"{ts}  {dial_hz / 1e6:9.3f} Rx {mode}  {snr:4d}  {dt:4.1f} "
            f"{int(round(audio_hz)):4d} ~  {msg}")


def run_decode(z, rate, slot_time, tune_hz, disp_off, span_hz, jt9_path, shm_dir, mode):
    """Write the slot WAV to shared memory, run jt9 in the given mode, and return decode records."""
    m = MODES[mode]
    stamp = time.strftime("%y%m%d_%H%M%S", time.gmtime(slot_time))
    path = os.path.join(shm_dir, stamp + ".wav")
    make_wav(z, rate, disp_off, span_hz, path, int(round(m["slot_s"] * FT8_AUDIO_RATE)))
    try:
        proc = subprocess.run([jt9_path] + m["jt9"] + [path],
                              capture_output=True, text=True, timeout=120)
        text = proc.stdout
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if proc.returncode != 0:
        first = (proc.stderr.strip().splitlines() or ["no error text"])[0]
        raise RuntimeError(f"jt9 exit {proc.returncode}: {first}")
    recs = []
    for ln in text.splitlines():
        m = DECODE_RE.match(ln)
        if not m:
            continue
        snr, dt, a_hz, raw = m.groups()
        # jt9 pads the message and may add a decoder tag ("a1", "? a1"); keep the tag on the
        # displayed line only, so the message itself is clean for parsing and highlighting
        ann_m = ANN_RE.match(raw.strip())
        msg = " ".join(ann_m.group(1).split())
        full = " ".join(filter(None, [msg, " ".join(ann_m.group(2).split())]))
        audio = disp_off + (float(a_hz) - FT8_AUDIO_CENTER)   # Hz relative to tuned frequency
        recs.append({
            "slot": slot_time,
            "mode": mode,
            "line": format_all_line(slot_time, tune_hz, int(snr), float(dt), audio, full, mode),
            "msg": msg,
            "call": sending_call(msg),
            "grid": sending_grid(msg),
            "snr": int(snr),
            "offset": int(round(audio)),                      # same audio offset as the waterfall axis
            "rf_hz": tune_hz + audio,                         # absolute RF of the tone start
        })
    return recs
