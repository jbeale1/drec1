#!/usr/bin/env python3
"""Zoomed view of the multi-carrier reply in a 2-channel I/Q WAV recording.

Left channel = I, right channel = Q (complex baseband).

Panels, all against time:
  1. Fine spectrogram of the reply, with the tracked spectral ridges overlaid.
  2. Ridge frequencies vs time (one line per tracked subcarrier).
  3. Envelope power vs time.

Examples:
    python3 reply_view.py rec.wav
    python3 reply_view.py rec.wav --t0 1.08 --t1 1.95        # include the ramp-up
    python3 reply_view.py rec.wav --nfft 1024 --span 3000 --show
"""

import argparse
import struct

import matplotlib
import numpy as np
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
        pos = body + size + (size & 1)
    if fmt is None or data is None:
        raise ValueError(f"{path}: missing fmt or data chunk")

    audio_format, channels, rate, _, _, bits = fmt
    if channels != 2:
        raise ValueError(f"expected 2 channels (I, Q), found {channels}")
    if audio_format == 3 and bits == 32:
        x = np.frombuffer(data, dtype="<f4").astype(np.float64)
    elif audio_format == 1 and bits == 16:
        x = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
    else:
        raise ValueError(f"unsupported WAV format {audio_format}, {bits}-bit")

    x = x[: len(x) // 2 * 2].reshape(-1, 2)
    return x[:, 0] + 1j * x[:, 1], rate


def spectrogram(seg, fs, nfft, hop):
    """Return (freqs_hz, times_s, psd_db[frame, bin], envelope_db[frame])."""
    win = get_window("hann", nfft)
    norm = fs * np.sum(win ** 2)
    n = 1 + (len(seg) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    spec = np.fft.fftshift(np.fft.fft(seg[idx] * win, axis=1), axes=1)
    psd = np.abs(spec) ** 2 / norm
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))
    times = (hop * np.arange(n) + nfft / 2) / fs
    env_db = 10 * np.log10(psd.sum(axis=1) * (fs / nfft) + 1e-20)
    return freqs, times, 10 * np.log10(psd + 1e-20), env_db


def track_ridges(freqs, psd_db, floor_db, max_jump_hz, min_frames, max_peaks=6):
    """Greedy nearest-neighbour linking of spectral peaks across frames.

    Each peak is parabolically interpolated for sub-bin frequency. Returns a
    list of tracks, each a dict with 'frames', 'f' (Hz) and 'lvl' (dB) lists.
    """
    df = freqs[1] - freqs[0]
    tracks = []
    for i, row in enumerate(psd_db):
        k = np.where((row[1:-1] > row[:-2]) & (row[1:-1] >= row[2:]) & (row[1:-1] > floor_db))[0] + 1
        k = k[np.argsort(row[k])[::-1][:max_peaks]]

        peaks = []
        for j in k:
            a, b, c = row[j - 1], row[j], row[j + 1]
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if den != 0 else 0.0
            peaks.append((b - 0.25 * (a - c) * d, freqs[j] + d * df))
        peaks.sort(reverse=True)

        open_tracks = [t for t in tracks if i - t["frames"][-1] <= 2]
        taken = set()
        for lvl, f in peaks:
            best, best_d = None, max_jump_hz
            for t in open_tracks:
                if id(t) in taken:
                    continue
                dd = abs(f - t["f"][-1])
                if dd < best_d:
                    best, best_d = t, dd
            if best is None:
                best = {"frames": [], "f": [], "lvl": []}
                tracks.append(best)
            else:
                taken.add(id(best))
            best["frames"].append(i)
            best["f"].append(f)
            best["lvl"].append(lvl)

    return [t for t in tracks if len(t["frames"]) >= min_frames]


def plot(freqs, times, psd_db, env_db, tracks, args, tune_hz, out_path):
    import matplotlib.pyplot as plt

    band = np.abs(freqs) <= args.span
    f_band = freqs[band] / 1e3
    p_band = psd_db[:, band].T                     # rows = frequency, cols = time
    vmax = float(p_band.max())

    fig, (a1, a2, a3) = plt.subplots(
        3, 1, figsize=(11, 12), sharex=True,
        gridspec_kw={"height_ratios": [3, 2, 1]})

    a1.imshow(p_band, origin="lower", aspect="auto", cmap="magma",
              vmin=vmax - 40, vmax=vmax, interpolation="nearest",
              extent=(times[0], times[-1], f_band[0], f_band[-1]))
    for t in tracks:
        a1.plot(times[t["frames"]], np.array(t["f"]) / 1e3, color="cyan", lw=0.8)
    a1.set_ylabel("Baseband frequency (kHz)")
    a1.set_title("Reply spectrogram with tracked ridges (cyan)")

    colours = plt.cm.tab20(np.linspace(0, 1, max(len(tracks), 2)))
    for c, t in zip(colours, tracks):
        a2.plot(times[t["frames"]], np.array(t["f"]) / 1e3, color=c, lw=1.2)
    a2.set_ylabel("Ridge frequency (kHz)")
    a2.set_ylim(-args.span / 1e3, args.span / 1e3)
    a2.grid(alpha=0.3)
    a2.set_title(f"{len(tracks)} tracked ridges, frequency vs time")

    a3.plot(times, env_db, lw=0.9)
    a3.set_ylabel("Envelope (dB)")
    a3.set_xlabel("Time from start of recording (s)")
    a3.grid(alpha=0.3)

    tune_txt = f"tune {tune_hz / 1e6:.6f} MHz, " if tune_hz else ""
    fig.suptitle(f"{tune_txt}reply {args.t0:.2f}-{args.t1:.2f} s, {args.nfft}-pt FFT "
                 f"({fs_bin(args):.1f} Hz bins), hop {args.hop}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print("wrote", out_path)
    if args.show:
        plt.show()


def fs_bin(args):
    return args.fs / args.nfft


def main():
    ap = argparse.ArgumentParser(description="Zoomed spectrogram and ridge tracks of the reply.")
    ap.add_argument("wav", help="I/Q WAV file (left = I, right = Q)")
    ap.add_argument("--t0", type=float, default=1.32, help="reply start, s (default 1.32)")
    ap.add_argument("--t1", type=float, default=1.91, help="reply end, s (default 1.91)")
    ap.add_argument("--nfft", type=int, default=512, help="FFT length (default 512)")
    ap.add_argument("--hop", type=int, default=64, help="samples between frames (default 64)")
    ap.add_argument("--span", type=float, default=4000.0, help="+/- Hz shown and tracked (default 4000)")
    ap.add_argument("--snr", type=float, default=15.0, help="peak threshold above noise, dB (default 15)")
    ap.add_argument("--jump", type=float, default=400.0, help="max ridge move between frames, Hz (default 400)")
    ap.add_argument("--min-ms", type=float, default=100.0, help="min track length, ms (default 100)")
    ap.add_argument("--tune-hz", type=float, help="tune frequency in Hz, for the title")
    ap.add_argument("--out", help="output PNG (default: <wav>_reply.png)")
    ap.add_argument("--show", action="store_true", help="open a window as well as saving")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")

    iq, fs = read_iq_wav(args.wav)
    args.fs = fs
    i0, i1 = int(round(args.t0 * fs)), int(round(args.t1 * fs))
    seg = iq[i0:i1]
    if len(seg) < args.nfft:
        raise SystemExit("reply segment is shorter than one FFT frame")

    freqs, times, psd_db, env_db = spectrogram(seg, fs, args.nfft, args.hop)
    times = times + args.t0

    band = np.abs(freqs) <= args.span
    floor_db = np.percentile(psd_db[:, band], 10) + args.snr
    min_frames = max(1, int(round(args.min_ms / 1e3 * fs / args.hop)))
    tracks = track_ridges(freqs[band], psd_db[:, band], floor_db,
                          args.jump, min_frames)
    print(f"{len(tracks)} ridge tracks, floor {floor_db:.1f} dB")

    out = args.out or args.wav.rsplit(".", 1)[0] + "_reply.png"
    plot(freqs, times, psd_db, env_db, tracks, args, args.tune_hz, out)


if __name__ == "__main__":
    main()
