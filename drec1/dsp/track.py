"""Track mode: follows each signal across display rows and logs every transmission."""

from datetime import datetime, timezone

import numpy as np


# Track mode: follows each signal in the span across display rows and reports every transmission.
# A new transmission must rise well above the band floor; an existing one continues while it stays
# above a lower level (hysteresis), so the skirts of a strong signal do not start tracks of their own.
# Runs are matched to tracks by frequency extent, so a transmission and its reply on the same
# frequency are split apart by the gap between them.
TRACK_START_DB = 12.0           # a new transmission must rise this far above the band floor

TRACK_KEEP_DB = 6.0             # an existing one continues while above this

TRACK_SMOOTH_KHZ = 0.5          # spectrum is smoothed over this width before thresholding

TRACK_MIN_WIDTH_KHZ = 0.5       # narrower runs are ignored

TRACK_MARGIN_KHZ = 0.5          # a run this close to a track's extent belongs to that track

TRACK_HANG_S = 0.03             # a dropout longer than this ends a transmission (keep it near one row)

TRACK_MIN_S = 0.10              # shorter tracks are not logged

TRACK_RECENT = 50               # finished transmissions remembered for the turnaround (gap) time

TRACK_CSV_FIELDS = ["track", "utc_start", "epoch_start", "dur_ms", "gap_ms",
                    "center_khz", "peak_db", "width_khz", "raw"]


class TrackDetector:
    """Track mode. feed() takes one display row at a time and returns the transmissions that ended
    on it. gap_ms is the time since the same frequency last went quiet, i.e. the turnaround."""

    def __init__(self):
        self.active = []        # transmissions in progress: frequency extent, level, timing
        self.recent = []        # (lo, hi, t_end) of finished transmissions, for the gap time
        self.next_id = 1

    def flush(self):
        """End every transmission in progress (retune, pause, leaving the mode). Returns their records."""
        out = [r for r in (self._close(tr) for tr in self.active) if r is not None]
        self.active = []
        self.recent = []
        return out

    def _close(self, tr):
        dur = tr["t_end"] - tr["t_start"]
        if dur < TRACK_MIN_S:
            return None                 # a blip: not a transmission, and not a gap reference either
        self.recent = (self.recent + [(tr["lo"], tr["hi"], tr["t_end"])])[-TRACK_RECENT:]
        return {"id": tr["id"], "t_start": tr["t_start"], "t_end": tr["t_end"], "dur_s": dur,
                "gap_s": tr["gap_s"], "center_khz": tr["csum"] / tr["n"],
                "peak_db": tr["peak"], "width_khz": tr["hi"] - tr["lo"]}

    def feed(self, row_db, freq_khz, t):
        """One display row at wall-clock time t (s). Returns the transmissions that ended on this row."""
        f = np.asarray(freq_khz, dtype=float)
        if f.size < 4:
            return []
        df = abs(f[1] - f[0]) or 1e-9
        n_sm = min(f.size, max(1, int(round(TRACK_SMOOTH_KHZ / df))))
        lin = 10.0 ** (np.asarray(row_db, dtype=float) / 10.0)
        sm = 10.0 * np.log10(np.convolve(lin, np.ones(n_sm) / n_sm, mode="same") + 1e-30)
        floor = float(np.percentile(sm, 25))
        keep = sm > floor + TRACK_KEEP_DB
        min_bins = max(2, int(round(TRACK_MIN_WIDTH_KHZ / df)))
        edges = np.flatnonzero(np.diff(np.concatenate(([0], keep.astype(np.int8), [0]))))
        updated = set()
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a < min_bins:
                continue
            lo, hi = sorted((float(f[a]), float(f[b - 1])))
            c = float(f[a:b].mean())
            pk = float(sm[a:b].max())
            match = next((tr for tr in self.active
                          if tr["lo"] - TRACK_MARGIN_KHZ <= hi and lo <= tr["hi"] + TRACK_MARGIN_KHZ),
                         None)
            if match is None:
                if pk - floor < TRACK_START_DB:
                    continue            # too faint to start a transmission
                prev = [te for rlo, rhi, te in self.recent
                        if rlo - TRACK_MARGIN_KHZ <= hi and lo <= rhi + TRACK_MARGIN_KHZ]
                match = {"id": self.next_id, "t_start": t, "t_end": t,
                         "gap_s": (t - max(prev)) if prev else None,
                         "lo": lo, "hi": hi, "csum": 0.0, "n": 0, "peak": pk}
                self.next_id += 1
                self.active.append(match)
            if id(match) in updated:
                match["lo"], match["hi"] = min(match["lo"], lo), max(match["hi"], hi)
            else:
                match["lo"], match["hi"] = lo, hi
                updated.add(id(match))
            match["t_end"] = t
            match["csum"] += c
            match["n"] += 1
            match["peak"] = max(match["peak"], pk)
        done, still = [], []
        for tr in self.active:
            if t - tr["t_end"] <= TRACK_HANG_S:
                still.append(tr)
            else:
                rec = self._close(tr)
                if rec is not None:
                    done.append(rec)
        self.active = still
        return done


def track_line(r, raw):
    """One decodes-pane line for a finished transmission."""
    unit = "dB (raw)" if raw else "dB SNR"
    stamp = datetime.fromtimestamp(r["t_start"], timezone.utc).strftime("%H:%M:%S.%f")[:-3]
    gap ="--" if r["gap_s"] is None else f"{r['gap_s'] * 1e3:.0f} ms"
    return (f"{stamp} UTC  track {r['id']:<4d} {r['center_khz'] / 1e3:.4f} MHz  "
            f"dur {r['dur_s'] * 1e3:.0f} ms  gap {gap}  peak {r['peak_db']:+.1f} {unit}  "
            f"width {r['width_khz']:.1f} kHz")


def track_csv_row(r, raw):
    t0 = datetime.fromtimestamp(r["t_start"], timezone.utc)
    return [r["id"], t0.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], f"{r['t_start']:.3f}",
            f"{r['dur_s'] * 1e3:.0f}", "" if r["gap_s"] is None else f"{r['gap_s'] * 1e3:.0f}",
            f"{r['center_khz']:.3f}", f"{r['peak_db']:.2f}", f"{r['width_khz']:.3f}", int(raw)]
