#!/usr/bin/env python3
"""Waterfall (spectrum vs time) plot for a 2-channel I/Q WAV recording.

Left channel = I, right channel = Q (complex baseband). Accepts 32-bit float
or 16-bit PCM WAV. An optional sidecar JSON supplies the tune frequency and
the carrier onset time, which are then marked on the plot.

Examples:
    python3 iq_waterfall.py rec.wav --json rec_info.json
    python3 iq_waterfall.py rec.wav --nfft 2048 --hop 512 --range 50 --show
"""

import argparse
import json
import struct
from datetime import datetime

import matplotlib
import numpy as np
from matplotlib.ticker import FormatStrFormatter
from scipy.signal import get_window


def read_iq_wav(path):
    """Return (complex baseband samples, sample rate in Hz)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE file")

    fmt = data = None
    pos = 12
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        size = struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        body = pos + 8
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", raw[body:body + 16])
        elif cid == b"data":
            data = raw[body:body + size]
        pos = body + size + (size & 1)  # chunks are word-aligned
    if fmt is None or data is None:
        raise ValueError(f"{path}: missing fmt or data chunk")

    audio_format, channels, rate, _, _, bits = fmt
    if channels != 2:
        raise ValueError(f"expected 2 channels (I, Q), found {channels}")
    if audio_format == 3 and bits == 32:          # IEEE float
        x = np.frombuffer(data, dtype="<f4").astype(np.float64)
    elif audio_format == 1 and bits == 16:        # PCM
        x = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
    else:
        raise ValueError(f"unsupported WAV format {audio_format}, {bits}-bit")

    x = x[: len(x) // 2 * 2].reshape(-1, 2)
    return x[:, 0] + 1j * x[:, 1], rate


def waterfall(iq, fs, nfft, hop):
    """Return (freqs_hz, times_s, psd_db[frame, bin], total_db[frame])."""
    win = get_window("hann", nfft)
    norm = fs * np.sum(win ** 2)                  # PSD normalisation, per Hz
    n_frames = 1 + (len(iq) - nfft) // hop
    psd = np.empty((n_frames, nfft), dtype=np.float32)

    block = 4096                                  # frames per block, bounds memory
    for s in range(0, n_frames, block):
        e = min(n_frames, s + block)
        idx = np.arange(nfft)[None, :] + hop * np.arange(s, e)[:, None]
        spec = np.fft.fftshift(np.fft.fft(iq[idx] * win, axis=1), axes=1)
        psd[s:e] = (np.abs(spec) ** 2 / norm).astype(np.float32)

    total_db = 10 * np.log10(psd.sum(axis=1, dtype=np.float64) * (fs / nfft) + 1e-20)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))
    times = (hop * np.arange(n_frames) + nfft / 2) / fs
    return freqs, times, 10 * np.log10(psd + 1e-20), total_db


def plot(freqs, times, spec_db, total_db, args, fs, tune_hz, onset_s, out_path):
    import matplotlib.pyplot as plt

    if tune_hz:
        x = (tune_hz + freqs) / 1e6
        xlabel = "Frequency (MHz)"
    else:
        x = freqs / 1e3
        xlabel = "Baseband frequency (kHz)"

    vmax = float(spec_db.max())
    vmin = vmax - args.range_db

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 8), sharey=True,
                                  gridspec_kw={"width_ratios": [4, 1]})
    im = ax.imshow(spec_db, origin="upper", aspect="auto", cmap="viridis",
                   vmin=vmin, vmax=vmax, interpolation="nearest",
                   extent=(x[0], x[-1], times[-1], times[0]))
    fig.colorbar(im, ax=ax, label="PSD (dB, relative)", pad=0.02)

    ax2.plot(total_db, times, lw=0.8)
    ax2.set_xlabel("Total power (dB)")
    ax2.grid(alpha=0.3)

    if onset_s is not None:
        ax.axhline(onset_s, color="w", ls="--", lw=0.8)
        ax.text(x[0], onset_s, " carrier onset", color="w", va="bottom", fontsize=8)
        ax2.axhline(onset_s, color="k", ls="--", lw=0.8)

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Time from start of recording (s)")
    ax.set_ylim(times[-1], times[0])
    if tune_hz:
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))

    title = f"{fs / 1e3:g} kHz sample rate, {args.nfft}-pt FFT, hop {args.hop}"
    if tune_hz:
        title = f"Tune {tune_hz / 1e6:.6f} MHz - " + title
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print("wrote", out_path)
    if args.show:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description="Waterfall plot of a 2-channel I/Q WAV file.")
    ap.add_argument("wav", help="I/Q WAV file (left = I, right = Q)")
    ap.add_argument("--json", help="sidecar JSON with tune_hz, start_utc, carrier_onset_utc")
    ap.add_argument("--tune-hz", type=float, help="tune frequency in Hz when no sidecar is given")
    ap.add_argument("--nfft", type=int, default=1024, help="FFT length (default 1024)")
    ap.add_argument("--hop", type=int, default=256, help="samples between FFT frames (default 256)")
    ap.add_argument("--range", dest="range_db", type=float, default=60.0,
                    help="colour range in dB below the peak (default 60)")
    ap.add_argument("--out", help="output PNG (default: <wav>_waterfall.png)")
    ap.add_argument("--show", action="store_true", help="open a window as well as saving")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")

    iq, fs = read_iq_wav(args.wav)
    if len(iq) < args.nfft:
        raise SystemExit("recording is shorter than one FFT frame")

    tune_hz = args.tune_hz
    onset_s = None
    if args.json:
        with open(args.json) as fh:
            info = json.load(fh)
        tune_hz = info.get("tune_hz", tune_hz)
        if "start_utc" in info and "carrier_onset_utc" in info:
            t0 = datetime.fromisoformat(info["start_utc"])
            onset_s = (datetime.fromisoformat(info["carrier_onset_utc"]) - t0).total_seconds()

    freqs, times, spec_db, total_db = waterfall(iq, fs, args.nfft, args.hop)
    out = args.out or args.wav.rsplit(".", 1)[0] + "_waterfall.png"
    plot(freqs, times, spec_db, total_db, args, fs, tune_hz, onset_s, out)


if __name__ == "__main__":
    main()
