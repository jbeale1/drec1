"""
FSK16-128 shared definitions: waveform, FEC, interleaving, field packing and detection.

Waveform (48 kHz mono, 4.0 s total):
  0.0 - 0.4 s   linear chirp across the data band, 1000 -> 2270 Hz, used for timing
  0.4 - 0.8 s   four known 128-FSK symbols spread across the band, used for an SNR check
  0.8 - 4.0 s   32 data symbols of 100 ms each, 128-FSK, tone 1000 + 10*m Hz (m = 0..127)

Coding: 112 information bits -> rate-1/2 K=7 tail-biting convolutional code (171, 133 octal)
-> 224 coded bits -> 7 x 32 block interleaver -> 32 symbols of 7 bits (natural binary, MSB first).

Information bits: 2-bit type, 94-bit payload, CRC-16/CCITT-FALSE (binascii.crc_hqx, init 0xFFFF)
over the first 96 bits.
  type 0 CALL: callsign 28 bits | SSID 4 bits | status 14 bits | text 8 six-bit characters
  type 1 TEXT: fifteen 6-bit characters | 4 spare bits
  type 2 REF : 14-bit hash of the callsign (SHA-256) | thirteen 6-bit characters | 2 spare bits
  type 3     : reserved

Callsign packing (as in FT8/WSPR): 6 characters, each position from its own alphabet.
A callsign must have a digit in its first three characters; it is left-padded with spaces
so that the last such digit sits at position 3.
"""
import binascii
import hashlib

import numpy as np

FS = 48000
SPS = 4800                  # samples per symbol (100 ms)
N_BITS = 7                  # bits per symbol
N_TONES = 1 << N_BITS       # 128 tones: 1000 to 2270 Hz, inside the flat part of the audio response
F_BASE = 1000.0
F_STEP = 10.0               # tone spacing equals 1 / symbol time, so the tones are orthogonal
AMP = 0.5                   # -6 dBFS peak

RAMP = 240                  # 5 ms raised-cosine transition at symbol edges
H = RAMP // 2

CHIRP_S = 0.4
CHIRP_F0 = F_BASE                          # sweep covers the whole data band
CHIRP_F1 = F_BASE + F_STEP * (N_TONES - 1)
CHIRP_N = int(round(CHIRP_S * FS))

PREAMBLE = [0, 42, 85, 127]               # 1000, 1420, 1850, 2270 Hz: spread across the data band
N_PRE = len(PREAMBLE)
N_DATA = 32
FRAME_N = CHIRP_N + (N_PRE + N_DATA) * SPS  # 192000 samples = 4.0 s

N_INFO = 112                # information bits per frame
N_CODED = 2 * N_INFO        # 224 coded bits = N_DATA * N_BITS
PAYLOAD_BITS = 94
TYPE_CALL, TYPE_TEXT, TYPE_REF, TYPE_RSV = 0, 1, 2, 3
TYPE_NAMES = {TYPE_CALL: "CALL", TYPE_TEXT: "TEXT", TYPE_REF: "REF", TYPE_RSV: "RESERVED"}
TEXT_SET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ./-?"
CALL_TEXT_LEN, TEXT_LEN, REF_TEXT_LEN = 8, 15, 13
CALL_RADIX = (37, 36, 10, 27, 27, 27)
DIGITS = "0123456789"
G1, G2 = 0o171, 0o133
PERM = np.arange(N_CODED).reshape(N_BITS, N_DATA).T.ravel()  # symbol j carries coded bits j, j+32, ...

_n = np.arange(SPS) / FS
_BASIS = np.exp(-2j * np.pi * (F_BASE + F_STEP * np.arange(N_TONES))[:, None] * _n[None, :])


def _parity(x):
    return bin(x).count("1") & 1


def tone_freq(m):
    return F_BASE + F_STEP * m


# ---------------------------------------------------------------- waveform

def make_chirp():
    t = np.arange(CHIRP_N) / FS
    phase = 2 * np.pi * (CHIRP_F0 * t + (CHIRP_F1 - CHIRP_F0) * t * t / (2 * CHIRP_S))
    w = np.ones(CHIRP_N)
    k = np.arange(2 * H)
    w[:2 * H] = np.sin(np.pi / 2 * k / (2 * H)) ** 2
    w[-2 * H:] = np.cos(np.pi / 2 * k / (2 * H)) ** 2
    return AMP * w * np.cos(phase)


def build_frame(data_syms):
    """Return the FRAME_N-sample waveform for 32 data symbols (values 0..N_TONES-1)."""
    seq = list(PREAMBLE) + [int(s) for s in data_syms]
    assert len(seq) == N_PRE + N_DATA
    out = np.zeros(FRAME_N + 2 * H)
    out[H:H + CHIRP_N] += make_chirp()
    n_rel = np.arange(-H, SPS + H)
    w = np.ones(SPS + 2 * H)
    k = np.arange(2 * H)
    w[:2 * H] = np.sin(np.pi / 2 * k / (2 * H)) ** 2
    w[SPS:] = np.cos(np.pi / 2 * k / (2 * H)) ** 2
    for j, m in enumerate(seq):
        seg = AMP * w * np.sin(2 * np.pi * tone_freq(m) * n_rel / FS)
        s0 = CHIRP_N + j * SPS
        out[s0:s0 + SPS + 2 * H] += seg
    return out[H:H + FRAME_N]


def symbol_energies(x, start, count):
    """Noncoherent tone energies for `count` consecutive symbols beginning at sample `start`."""
    idx = start + np.arange(count)[:, None] * SPS + np.arange(SPS)[None, :]
    Z = x[idx] @ _BASIS.T
    return np.abs(Z) ** 2


# ---------------------------------------------------------------- convolutional code

def conv_encode(bits):
    """Rate-1/2 K=7 tail-biting encoder. N_INFO input bits give 2 * N_INFO coded bits."""
    n = len(bits)
    s0 = 0
    for j in range(6):
        s0 |= int(bits[n - 1 - j]) << (5 - j)
    state = s0
    out = np.zeros(2 * n, dtype=np.uint8)
    for t in range(n):
        reg = (int(bits[t]) << 6) | state
        out[2 * t] = _parity(reg & G1)
        out[2 * t + 1] = _parity(reg & G2)
        state = reg >> 1
    assert state == s0
    return out


_S = np.arange(64)
_PRED = np.stack([((_S & 31) << 1) | b for b in (0, 1)], axis=1)  # two predecessors per state
_INB = _S >> 5                                                     # input bit that enters each state
_Y1 = np.empty((64, 2))
_Y2 = np.empty((64, 2))
for _s in range(64):
    for _u in range(2):
        _reg = (_u << 6) | _s
        _Y1[_s, _u] = 1 - 2 * _parity(_reg & G1)
        _Y2[_s, _u] = 1 - 2 * _parity(_reg & G2)


def viterbi_tail_biting(L):
    """
    Soft-decision tail-biting Viterbi. L has shape (n, 2): soft values for the two coded
    bits of each trellis step, positive meaning bit 0 is more likely.
    Tries every starting state (the start state must equal the end state) and returns
    (n information bits, path metric).
    """
    n = L.shape[0]
    best_metric, best = -np.inf, None
    for start in range(64):
        score = np.full(64, -np.inf)
        score[start] = 0.0
        dec = np.zeros((n, 64), dtype=np.int8)
        for t in range(n):
            inc = L[t, 0] * _Y1[_PRED, _INB[:, None]] + L[t, 1] * _Y2[_PRED, _INB[:, None]]
            cand = score[_PRED] + inc
            dec[t] = np.argmax(cand, axis=1)
            score = cand[np.arange(64), dec[t]]
        if score[start] > best_metric:
            best_metric, best = score[start], (start, dec)
    start, dec = best
    bits = np.zeros(n, dtype=np.uint8)
    ns = start
    for t in range(n - 1, -1, -1):
        bits[t] = ns >> 5
        ns = _PRED[ns, dec[t, ns]]
    return bits, best_metric


# ---------------------------------------------------------------- bit and symbol mapping

def int_to_bits(v, n=N_INFO):
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


def bits_to_int(bits):
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def info_to_symbols(V):
    """112-bit frame integer -> 32 symbol values (0..N_TONES-1)."""
    c = conv_encode(int_to_bits(V))[PERM]
    weights = np.array([1 << (N_BITS - 1 - i) for i in range(N_BITS)])
    return c.reshape(N_DATA, N_BITS).dot(weights)


def energies_to_llr(E):
    m = np.arange(N_TONES)
    llr = np.empty((E.shape[0], N_BITS))
    for i in range(N_BITS):
        bit = (m >> (N_BITS - 1 - i)) & 1
        llr[:, i] = E[:, bit == 0].max(axis=1) - E[:, bit == 1].max(axis=1)
    return llr / (E.mean() + 1e-30)


def decode_energies(E):
    """32 x N_TONES tone energies -> (112-bit frame integer, path metric)."""
    s = energies_to_llr(E).reshape(-1)
    c = np.empty(N_CODED)
    c[PERM] = s
    bits, metric = viterbi_tail_biting(c.reshape(N_INFO, 2))
    return bits_to_int(bits), metric


# ---------------------------------------------------------------- callsigns and text

def _parity_check_char(ch, allowed):
    if ch not in allowed:
        raise ValueError(f"character {ch!r} cannot be packed in a callsign")
    return ch


def _enc37(ch):
    if ch == " ":
        return 0
    if ch in DIGITS:
        return 1 + int(ch)
    return 11 + ord(_parity_check_char(ch, "ABCDEFGHIJKLMNOPQRSTUVWXYZ")) - 65


def _enc36(ch):
    if ch in DIGITS:
        return int(ch)
    return 10 + ord(_parity_check_char(ch, "ABCDEFGHIJKLMNOPQRSTUVWXYZ")) - 65


def _enc27(ch):
    if ch == " ":
        return 0
    return 1 + ord(_parity_check_char(ch, "ABCDEFGHIJKLMNOPQRSTUVWXYZ")) - 65


def _dec37(v):
    if v == 0:
        return " "
    if v <= 10:
        return DIGITS[v - 1]
    return chr(65 + v - 11)


def _dec36(v):
    return DIGITS[v] if v < 10 else chr(65 + v - 10)


def _dec27(v):
    return " " if v == 0 else chr(64 + v)


def parse_call(s):
    """'N8JUF-10' -> ('N8JUF', 10). The SSID is 0..15."""
    s = s.strip().upper()
    ssid = 0
    if "-" in s:
        base, num = s.rsplit("-", 1)
        if not num.isdigit() or not 0 <= int(num) <= 15:
            raise ValueError(f"bad SSID in {s!r}; use 0..15")
        ssid, s = int(num), base
    if not s or len(s) > 6 or not all(ch.isascii() and ch.isalnum() for ch in s):
        raise ValueError(f"callsign {s!r} is not 1-6 letters/digits")
    return s, ssid


def canonical(s):
    base, ssid = parse_call(s)
    return base + (f"-{ssid}" if ssid else "")


def call_hash14(s):
    digest = hashlib.sha256(canonical(s).encode()).digest()
    return int.from_bytes(digest[:2], "big") >> 2


def pack_call(base):
    digits = [i for i, ch in enumerate(base[:3]) if ch in DIGITS]
    if not digits:
        raise ValueError(f"{base!r}: needs a digit in its first three characters")
    c = " " * (2 - digits[-1]) + base
    if len(c) > 6:
        raise ValueError(f"{base!r} does not fit the 6-character callsign packing")
    c = c.ljust(6)
    vals = [_enc37(c[0]), _enc36(c[1]), _enc36(c[2]), _enc27(c[3]), _enc27(c[4]), _enc27(c[5])]
    if c[2] not in DIGITS:
        raise ValueError(f"{base!r}: digit must sit at position 3 after padding")
    v = 0
    for val, r in zip(vals, CALL_RADIX):
        v = v * r + val
    return v


def unpack_call(v):
    vals = []
    for r in reversed(CALL_RADIX):
        vals.append(v % r)
        v //= r
    vals.reverse()
    chars = [_dec37(vals[0]), _dec36(vals[1]), DIGITS[vals[2]],
             _dec27(vals[3]), _dec27(vals[4]), _dec27(vals[5])]
    return "".join(chars).strip()


def pack_text(text, n):
    text = text.upper()
    if len(text) > n:
        raise ValueError(f"text longer than {n} characters")
    v = 0
    for ch in text.ljust(n):
        if ch not in TEXT_SET:
            raise ValueError(f"character {ch!r} is not in the text set")
        v = (v << 6) | TEXT_SET.index(ch)
    return v


def unpack_text(v, n):
    out = []
    for i in range(n):
        code = (v >> (6 * (n - 1 - i))) & 63
        out.append(TEXT_SET[code] if code < len(TEXT_SET) else "?")
    return "".join(out).rstrip()


# ---------------------------------------------------------------- frame fields

def _finish(body96):
    crc = binascii.crc_hqx(body96.to_bytes(12, "big"), 0xFFFF)
    return (body96 << 16) | crc


def make_call_frame(call, status=0, text=""):
    base, ssid = parse_call(call)
    if not 0 <= status < (1 << 14):
        raise ValueError("status must be 0..16383")
    payload = (pack_call(base) << 66) | (ssid << 62) | (status << 48) | pack_text(text, CALL_TEXT_LEN)
    return _finish((TYPE_CALL << PAYLOAD_BITS) | payload)


def make_text_frame(text):
    payload = pack_text(text, TEXT_LEN) << 4
    return _finish((TYPE_TEXT << PAYLOAD_BITS) | payload)


def make_ref_frame(call, text=""):
    payload = (call_hash14(call) << 80) | (pack_text(text, REF_TEXT_LEN) << 2)
    return _finish((TYPE_REF << PAYLOAD_BITS) | payload)


def parse_frame(V):
    body = V >> 16
    crc_ok = binascii.crc_hqx(body.to_bytes(12, "big"), 0xFFFF) == (V & 0xFFFF)
    t = (body >> PAYLOAD_BITS) & 3
    p = body & ((1 << PAYLOAD_BITS) - 1)
    fr = {"type": t, "crc_ok": crc_ok}
    if t == TYPE_CALL:
        base = unpack_call((p >> 66) & ((1 << 28) - 1))
        ssid = (p >> 62) & 15
        fr["call"] = f"{base}-{ssid}" if ssid else base
        fr["status"] = (p >> 48) & 0x3FFF
        fr["text"] = unpack_text(p & ((1 << 48) - 1), CALL_TEXT_LEN)
    elif t == TYPE_TEXT:
        fr["text"] = unpack_text((p >> 4) & ((1 << 90) - 1), TEXT_LEN)
    elif t == TYPE_REF:
        fr["hash"] = (p >> 80) & 0x3FFF
        fr["text"] = unpack_text((p >> 2) & ((1 << 78) - 1), REF_TEXT_LEN)
    return fr
