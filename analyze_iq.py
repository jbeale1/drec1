"""Replay one drec1 IQ recording through the FSK16 monitor and report the sweep correlation and levels.
usage: python3 -I analyze_iq.py <recording.wav>"""

import sys
import time

import numpy as np
import scipy.signal as ssig

sys.path.insert(0, "drec1")
from drec1.dsp.ring import RingBuffer          # noqa: E402
from drec1.fsk16 import core as F              # noqa: E402
from drec1.fsk16 import monitor as M           # noqa: E402

RATE = 192000
TUNE_HZ = 145600000


def read_iq(path):
    raw = np.fromfile(path, dtype="<f4", offset=44)          # 32-bit float, I then Q, after the 44-byte header
    return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)


def rho_series(audio):
    c = ssig.correlate(audio, M.CHIRP, mode="valid", method="fft")
    e = np.concatenate([[0.0], np.cumsum(audio * audio)])
    m = len(audio) - F.CHIRP_N + 1
    win = e[F.CHIRP_N:F.CHIRP_N + m] - e[:m]
    return np.abs(c) / (np.sqrt(np.maximum(win, 1e-30)) * M.CHIRP_NORM)


def main(path):
    x = read_iq(path)
    print(f"{path}: {x.size} IQ samples, {x.size / RATE:.3f} s")

    # 1. the program's own monitor, fed the file as the receiver would deliver it
    ring = RingBuffer(RATE * 20)
    mon = M.FskMonitor(ring, RATE)
    mon.retarget(TUNE_HZ, -10000.0, 10000.0)
    frames, msgs = [], []
    for i in range(0, x.size, 8192):
        ring.push(x[i:i + 8192])
        fr, ms = mon.process()
        frames += fr
        msgs += ms
    for _ in range(20):
        time.sleep(0.1)
        fr, ms = mon.process()
        frames += fr
        msgs += ms
    print(f"monitor frames: {len(frames)}   messages: {msgs}")
    for rec in frames:
        print("  ", M.fsk_line(rec))

    # 2. the sweep correlation over the whole recording, on the monitor's own audio
    a = mon.aud.a_pre
    audio = np.real(a.read(0, a.total)).astype(np.float64)
    fs_a = AUD = 48000
    rho = rho_series(audio)
    print(f"audio {audio.size / fs_a:.3f} s; sweep score: max {rho.max():.3f} at {np.argmax(rho) / fs_a:.3f} s, "
          f"median {np.median(rho):.4f}, 99th percentile {np.percentile(rho, 99):.4f}")
    peaks, _ = ssig.find_peaks(rho, height=0.05, distance=int(0.4 * fs_a))
    for p in peaks[np.argsort(rho[peaks])[::-1][:6]]:
        print(f"   peak {rho[p]:.3f} at {p / fs_a:.3f} s")

    # 3. channel levels from the IQ: the sweep frame and the second before it
    for label, (t0, t1) in {"first sweep region": (0.5, 0.5 + 4.0)}.items():
        i0 = int(round(t0 * RATE))
        sig = x[i0:i0 + int(4.0 * RATE)]
        print(f"{label}: channel signal {M.channel_db(sig, RATE):.1f} dBFS")
    print(f"quiet part, first 0.4 s: channel noise {M.noise_db(x[:int(0.4 * RATE)], RATE):.1f} dBFS")

    # 4. carrier offset and in-band audio energy
    f, P = ssig.welch(x[:int(2 * RATE)], fs=RATE, nperseg=8192, return_onesided=False)
    print(f"carrier peak offset from tune: {f[np.argmax(P)] / 1e3:.2f} kHz")
    f_a, P_a = ssig.welch(audio, fs=fs_a, nperseg=4096)
    band = (f_a >= 900) & (f_a <= 2400)
    print(f"audio energy in 900-2400 Hz: {10 * np.log10(P_a[band].sum() / P_a.sum()):.1f} dB of total")


if __name__ == "__main__":
    main(sys.argv[1])
