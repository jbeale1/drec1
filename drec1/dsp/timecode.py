"""WWV 100 Hz BCD time code: expected frames and the joint decoder over several minutes."""

from datetime import datetime, timezone

import numpy as np
import scipy.signal as ssig


WWV_FRAME_BAND_HZ = (90.0, 110.0)           # band of the 100 Hz time-code subcarrier in the envelope

WWV_FRAME_EDGE_MS = 30.0                    # time-code pulses start 30 ms into the second (NIST SP 250-67)

# WWV 100 Hz BCD time code. Layout follows NTP's WWV/H encoder (util/tg.c): one pulse per second,
# a 1-minute frame, and no subcarrier in second 0. Each pulse starts WWV_FRAME_EDGE_MS into the
# second and lasts 200 ms (binary 0), 500 ms (binary 1) or 800 ms (position identifier).
TC_P_SECONDS = (9, 19, 29, 39, 49, 59)      # position identifiers

TC_FIELDS = {                               # (second, weight), least significant bit first
    "year_units": ((4, 1), (5, 2), (6, 4), (7, 8)),
    "minute_units": ((10, 1), (11, 2), (12, 4), (13, 8)),
    "minute_tens": ((15, 10), (16, 20), (17, 40)),
    "hour_units": ((20, 1), (21, 2), (22, 4), (23, 8)),
    "hour_tens": ((25, 10), (26, 20)),
    "day_units": ((30, 1), (31, 2), (32, 4), (33, 8)),
    "day_tens": ((35, 10), (36, 20), (37, 40), (38, 80)),
    "day_hundreds": ((40, 100), (41, 200)),
    "year_tens": ((51, 10), (52, 20), (53, 40), (54, 80)),
}

TC_MAX_INT_S = 2            # larger whole-second disagreement with the PC clock: frame rejected

TC_NB = 100                 # 10 ms bins across the first second after each pulse-edge reference

TC_TAIL_S = 0.85             # bins from here on carry no pulse: used for the noise level

TC_BIN_S = 0.01

TC_ON_S = {"0": 0.2, "1": 0.5, "P": 0.8}   # subcarrier on-time of each pulse, from the edge

TC_SEARCH_MIN = 5          # candidate offset of the PC clock from true UTC, +/- whole minutes

TC_HIST_MIN = 15           # minutes of time-code frames kept for the joint decode

TC_MIN_MARGIN = 5.0       # log-likelihood margin (nats) the best offset needs over the next best


def tc_window(hist, t_last, t0, t1, fs):
    """Band-limited (90-110 Hz) envelope of the envelope history between wall times t0 and t1.
    Returns (t_abs, env): wall time and envelope of each sample, or (None, None)."""
    n = len(hist)
    j0 = n - 1 - int(round((t_last - t0) * fs))
    j1 = n - 1 - int(round((t_last - t1) * fs))
    if n < 10 or j0 < 0 or j1 > n - 1 or j1 <= j0:
        return None, None
    seg = hist[j0:j1 + 1]
    t_abs = t_last - (n - 1 - np.arange(j0, j1 + 1)) / fs
    sos = ssig.butter(4, list(WWV_FRAME_BAND_HZ), btype="bandpass", fs=fs, output="sos")
    bp = ssig.sosfiltfilt(sos, seg - float(np.mean(seg)))
    return t_abs, np.abs(ssig.hilbert(bp))


def tc_profiles(t_abs, env, delta, k0, count):
    """Mean envelope in TC_NB bins of TC_BIN_S across the first second after each whole PC-clock
    second k0..k0+count-1 (second boundaries at k + delta). Returns (count, TC_NB), or None if the
    window does not cover every second."""
    base = np.arange(k0, k0 + count, dtype=float) + delta
    if base[0] < t_abs[0] or base[-1] + 1.0 > t_abs[-1]:
        return None
    cs = np.concatenate([[0.0], np.cumsum(env)])
    edges = base[:, None] + np.arange(TC_NB + 1)[None, :] * TC_BIN_S
    idx = np.searchsorted(t_abs, edges)
    n = np.maximum(idx[:, 1:] - idx[:, :-1], 1)
    return (cs[idx[:, 1:]] - cs[idx[:, :-1]]) / n


def tc_template(on_s):
    """Expected subcarrier shape across the bins for one pulse: 1 while the subcarrier is on."""
    centre = (np.arange(TC_NB) + 0.5) * TC_BIN_S
    edge = WWV_FRAME_EDGE_MS / 1000.0
    return ((centre >= edge) & (centre < edge + on_s)).astype(float)


TC_TEMPLATES = {c: tc_template(s) for c, s in TC_ON_S.items()}


def tc_amp(prof, tmpl):
    """Least-squares amplitude of a template in each profile row (level offset free)."""
    g = tmpl - tmpl.mean()
    p = prof - prof.mean(axis=1, keepdims=True)
    return (p @ g) / float(g @ g)


def tc_sse(prof, tmpl, amp):
    """Residual sum of squares of each row for a template at a fixed amplitude (level offset free)."""
    r = prof - amp * tmpl[None, :]
    r = r - r.mean(axis=1, keepdims=True)
    return (r * r).sum(axis=1)


def tc_encode(epoch):
    """The 60-character frame for the UTC minute starting at epoch: '-' second 0, 'P' position
    identifiers, '0'/'1' elsewhere."""
    t = datetime.fromtimestamp(epoch, timezone.utc)
    yd = t.timetuple().tm_yday
    word = ["-"] + ["0"] * 59
    for p in TC_P_SECONDS:
        word[p] = "P"
    vals = {"minute_units": t.minute % 10, "minute_tens": (t.minute // 10) * 10,
            "hour_units": t.hour % 10, "hour_tens": (t.hour // 10) * 10,
            "day_units": yd % 10, "day_tens": ((yd // 10) % 10) * 10,
            "day_hundreds": (yd // 100) * 100,
            "year_units": t.year % 10, "year_tens": ((t.year // 10) % 10) * 10}
    for name, v in vals.items():
        for pos, w in sorted(TC_FIELDS[name], key=lambda x: -x[1]):
            if v >= w:
                word[pos] = "1"
                v -= w
    return "".join(word)


def tc_costs(rows, amp):
    """Cost of each symbol for each second's profile, columns '-', '0', '1', 'P' (scaled by
    2 x noise variance). A pulse-type symbol costs no more than leaving the second with no pulse,
    so a dropped pulse does not count against any candidate frame."""
    flat = tc_sse(rows, np.zeros(TC_NB), amp)
    cols = [flat] + [np.minimum(tc_sse(rows, TC_TEMPLATES[c], amp), flat) for c in "01P"]
    return np.stack(cols, axis=1)


def tc_solve(entries, search_min):
    """Joint time-code decode over several minutes. entries: (P, k0, delta, prof) per frame, where P
    is the PC-clock minute index of the frame's window, k0 its first PC second and prof its profiles.
    The true minute of entry P is P + d for one integer d, and the frame start within each window
    is one shared alignment s, because the PC clock's whole-second error is the same in every
    minute. Each (d, s) is scored by the summed likelihood of all entries. Returns the result dict
    for the newest entry."""
    SYM = {"-": 0, "0": 1, "1": 2, "P": 3}
    tail = int(round(TC_TAIL_S / TC_BIN_S))
    opts = []
    for P, k0, delta, prof in entries:
        # one noise variance per window, from bins after the last possible pulse, so that
        # alignments and candidate words are compared on the same scale
        sig2 = float(np.median(prof[:, tail:].var(axis=1)))
        per = {}
        if sig2 > 0:
            for s in range(prof.shape[0] - 59):
                rows = prof[s:s + 60]
                # keep every alignment: a weak or negative P median in one window must not
                # veto that alignment for all minutes; a floored amplitude makes it erased
                amp = max(float(np.median(tc_amp(rows[list(TC_P_SECONDS)], TC_TEMPLATES["P"]))), 1e-9)
                per[s] = (tc_costs(rows, amp), 2.0 * sig2)
        opts.append(per)
    if not all(opts):
        return {"time": None, "ok": False, "clock_ms": None, "bits": "", "conf": "",
                "reason": "no usable frame in the joint window"}
    common = set.intersection(*(set(o) for o in opts))
    if not common:
        return {"time": None, "ok": False, "clock_ms": None, "bits": "", "conf": "",
                "reason": "no alignment common to all minutes"}

    totals = {}
    for d in range(-search_min, search_min + 1):
        words = [np.array([SYM[c] for c in tc_encode((P + d) * 60)])
                 for P, _, _, _ in entries]
        for s in common:
            total = 0.0
            for idx, per in zip(words, opts):
                cost, two_nv = per[s]
                total += -float(cost[np.arange(60), idx].sum()) / two_nv
            totals[(d, s)] = total
    d_best, s_best = max(totals, key=totals.get)
    margin = totals[(d_best, s_best)] - max(v for (d, _), v in totals.items() if d != d_best)

    P, k0, delta, prof = entries[-1]
    E_last = (P + d_best) * 60
    word = tc_encode(E_last)
    idx = np.array([SYM[c] for c in word])
    cost, two_nv = opts[-1][s_best]
    conf = []
    for j in range(60):
        e = idx[j]
        other = min(cost[j, k] for k in range(4) if k != e)
        conf.append(str(max(0, min(9, int((other - cost[j, e]) / two_nv)))))
    whole = (k0 + s_best) - E_last
    ok = abs(whole) <= TC_MAX_INT_S and margin >= TC_MIN_MARGIN
    if ok:
        reason = f"ok, {len(entries)} minutes, offset {d_best:+d} min, margin {margin:.1f} nats"
    elif margin < TC_MIN_MARGIN:
        reason = f"not yet unique, margin {margin:.1f} nats over {len(entries)} minutes"
    else:
        reason = f"whole second differs from PC clock by {whole} s"
    start_t = datetime.fromtimestamp(E_last, timezone.utc)
    return {"time": start_t.strftime("%Y-%m-%d %H:%M"), "ok": ok,
            "clock_ms": (whole + delta) * 1000.0 if ok else None,
            "bits": word, "conf": "".join(conf), "reason": reason}
