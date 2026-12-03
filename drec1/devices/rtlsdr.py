"""RTL-SDR driver: a ctypes binding to librtlsdr for RTL2832U receivers (Nooelec, RTL-SDR Blog and
similar). Below the tuner's lower limit the RTL2832U's direct sampling input is used instead, which
reaches only DIRECT_RANGE_HZ. Between that and the tuner's limit nothing can be received."""

import ctypes
import ctypes.util
import os
import sys
import threading

import numpy as np

from drec1.devices.base import Found, SdrDevice

DIRECT_RANGE_HZ = (0.0, 28.8e6)

# rtlsdr_get_tuner_type() value -> (name, tunable ranges). The E4000 has a gap in its L-band range.
TUNERS = {
    1: ("E4000", ((53e6, 1112e6), (1252e6, 2222e6))),
    5: ("R820T", ((24e6, 1766e6),)),
}

# The RTL2832U accepts 225-300 kS/s and 900 kS/s-3.2 MS/s. Rates that are multiples of 48 kHz allow audio recording.
RTL_RATES = [240_000, 288_000, 960_000, 1_920_000, 2_400_000, 2_880_000, 3_200_000]

CB_T = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_uint32, ctypes.c_void_p)


def load_lib():
    if sys.platform == "win32":
        # Python 3.8+ does not search the script folder for a DLL's own dependencies, so add it.
        # The folder is the one holding drec1.py, which is beside the drec1 package.
        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        os.add_dll_directory(here)
        names = [os.path.join(here, "rtlsdr.dll"), os.path.join(here, "librtlsdr.dll"),
                 "rtlsdr.dll", "librtlsdr.dll"]
    else:
        found = ctypes.util.find_library("rtlsdr")
        names = ([found] if found else []) + ["librtlsdr.so.0", "librtlsdr.so", "librtlsdr.dylib"]
    lib, err = None, None
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError as e:
            err = e
    if lib is None:
        raise err

    dev_t = ctypes.c_void_p
    u32, i32 = ctypes.c_uint32, ctypes.c_int
    sigs = {
        "rtlsdr_get_device_count": ([], u32),
        "rtlsdr_get_device_usb_strings": ([u32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], i32),
        "rtlsdr_open": ([ctypes.POINTER(dev_t), u32], i32),
        "rtlsdr_close": ([dev_t], i32),
        "rtlsdr_get_tuner_type": ([dev_t], i32),
        "rtlsdr_get_tuner_gains": ([dev_t, ctypes.POINTER(i32)], i32),
        "rtlsdr_set_freq_correction": ([dev_t, i32], i32),
        "rtlsdr_set_tuner_gain_mode": ([dev_t, i32], i32),
        "rtlsdr_set_tuner_gain": ([dev_t, i32], i32),
        "rtlsdr_set_agc_mode": ([dev_t, i32], i32),
        "rtlsdr_set_sample_rate": ([dev_t, u32], i32),
        "rtlsdr_set_center_freq": ([dev_t, u32], i32),
        "rtlsdr_set_direct_sampling": ([dev_t, i32], i32),
        "rtlsdr_set_offset_tuning": ([dev_t, i32], i32),
        "rtlsdr_reset_buffer": ([dev_t], i32),
        "rtlsdr_read_async": ([dev_t, CB_T, ctypes.c_void_p, u32, u32], i32),
        "rtlsdr_cancel_async": ([dev_t], i32),
    }
    for fname, (argtypes, restype) in sigs.items():
        fn = getattr(lib, fname)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


class IqCorrector:
    """Removes the DC offset and the I/Q gain and phase imbalance of a direct-conversion tuner.

    The imbalance shows as a weak mirror image of each signal, about as far from the centre as the
    signal is. It is estimated from running statistics of the samples, which change slowly, and
    removed with a linear correction. The output keeps the input power."""

    def __init__(self, alpha=0.02):
        self.alpha = alpha          # weight of each buffer in the running statistics
        self.enabled = False
        self.reset()

    def reset(self):
        self.dc = None              # running DC offset of I and Q
        self.stats = None           # running power of I, power of Q, and their covariance

    def __call__(self, z):
        if z.size == 0:
            return z
        a = self.alpha
        i = z.real.astype(np.float64)
        q = z.imag.astype(np.float64)
        m = np.array([i.mean(), q.mean()])
        self.dc = m if self.dc is None else self.dc + a * (m - self.dc)
        ci = i - self.dc[0]
        cq = q - self.dc[1]
        s = np.array([np.mean(ci * ci), np.mean(cq * cq), np.mean(ci * cq)])
        self.stats = s if self.stats is None else self.stats + a * (s - self.stats)
        pi, pq, pc = self.stats
        if pi <= 1e-12 or pq <= 1e-12:          # no signal yet: only the DC offset is removed
            return (ci + 1j * cq).astype(np.complex64)
        # Make I and Q uncorrelated with equal power, keeping the average power of the input.
        target = 0.5 * (pi + pq)
        b = pc / pi
        qvar = max(pq - pc * pc / pi, 1e-12)
        oi = ci * np.sqrt(target / pi)
        oq = (cq - b * ci) * np.sqrt(target / qvar)
        return (oi + 1j * oq).astype(np.complex64)


class _Samples:
    """Turns each buffer from librtlsdr (unsigned 8-bit I, Q pairs) into complex samples on the ring."""

    def __init__(self, ring, corrector):
        self.ring = ring
        self.corrector = corrector
        # Keep a reference to the ctypes callback object for the whole run.
        self.cb = CB_T(self._on_buf)

    def _on_buf(self, buf, n, ctx):
        try:
            raw = np.ctypeslib.as_array(buf, shape=(n,)).astype(np.float32)
            raw = raw[: n // 2 * 2]
            raw -= 127.5
            raw *= 1.0 / 127.5
            z = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
            if self.corrector.enabled:
                z = self.corrector(z)
            self.ring.push(z)                                  # push copies the data
        except Exception:
            pass        # a callback must not raise; streaming continues with the next buffer


def _mhz(lo, hi):
    return f"{lo / 1e6:g}-{hi / 1e6:g} MHz"


class RtlSdr(SdrDevice):
    name = "RTL-SDR"
    freq_ranges_hz = (DIRECT_RANGE_HZ, (24e6, 2222e6))   # widest over the supported tuners
    range_label = "0-28.8 MHz or 24-2222 MHz (limits depend on the tuner)"
    default_rate = 240_000            # nearest valid rate to 192 kS/s that is a multiple of 48 kHz

    @classmethod
    def find(cls):
        cls.load_error = None
        try:
            lib = load_lib()
        except OSError as e:
            cls.load_error = f"{e} (put rtlsdr.dll beside drec1.py)"
            return []
        found = []
        for i in range(lib.rtlsdr_get_device_count()):
            m, p, s = (ctypes.create_string_buffer(256) for _ in range(3))
            ok = lib.rtlsdr_get_device_usb_strings(i, m, p, s) == 0
            serial = s.value.decode(errors="replace") if ok else ""
            text = f"{m.value.decode(errors='replace')} {p.value.decode(errors='replace')}".strip()
            label = f"{text or 'RTL-SDR'}  serial {serial or 'none'}  (index {i})"
            found.append(Found("rtlsdr", cls, label, serial, i, i))
        return found

    @classmethod
    def add_arguments(cls, ap):
        ap.add_argument("--gain", default="auto",
                        help="tuner gain in dB from the tuner's list, or auto (default auto)")
        ap.add_argument("--ppm", type=int, default=0, help="frequency correction in ppm (default 0)")
        ap.add_argument("--direct", choices=["i", "q"], default="q",
                        help="ADC input used below the tuner's range (default q; the GUI can change it)")
        ap.add_argument("--offset", choices=["on", "off"], default="on",
                        help="offset tuning, in tuner mode (default on)")
        ap.add_argument("--iq-correct", choices=["auto", "on", "off"], default="auto",
                        help="remove the I/Q image (default auto: on for the E4000, off for the R820T)")

    @classmethod
    def check_args(cls, ap, args):
        if args.gain != "auto":
            try:
                float(args.gain)
            except ValueError:
                ap.error("--gain must be auto or a gain in dB")

    def __init__(self, selector=None):
        super().__init__()
        self.lib = load_lib()
        self.dev = ctypes.c_void_p()
        self._rx = None
        self._thread = None
        index = 0 if selector is None else int(selector)
        if self.lib.rtlsdr_open(ctypes.byref(self.dev), index) != 0:
            sys.exit("rtlsdr_open() failed")
        kind = self.lib.rtlsdr_get_tuner_type(self.dev)
        if kind not in TUNERS:
            self.lib.rtlsdr_close(self.dev)
            sys.exit(f"tuner type {kind} is not supported yet (E4000 and R820T are)")
        self.tuner_kind = kind
        tuner_name, tuner_ranges = TUNERS[kind]
        self.name = f"RTL-SDR {tuner_name}"
        self.tuner_min = min(lo for lo, _ in tuner_ranges)
        self.freq_ranges_hz = (DIRECT_RANGE_HZ,) + tuner_ranges
        self.range_label = ", ".join([_mhz(*DIRECT_RANGE_HZ)] + [_mhz(lo, hi) for lo, hi in tuner_ranges]) \
            + f" ({tuner_name})"
        n = self.lib.rtlsdr_get_tuner_gains(self.dev, None)
        buf = (ctypes.c_int * max(n, 1))()
        n = self.lib.rtlsdr_get_tuner_gains(self.dev, buf)
        self.gains = [buf[i] for i in range(n)]          # tenths of a dB
        self.direct_input = 2                             # 2 = Q input (default), 1 = I input
        self.offset = True
        self.mode = 0                                     # 0 = tuner, 1 or 2 = direct sampling
        self.iq = IqCorrector()
        self.iq.enabled = kind == 1                       # auto: on for the E4000, whose I/Q is unbalanced

    has_direct_input = True

    def set_direct_input(self, q):
        """Choose the Q input (True) or the I input (False). Applied at once if direct sampling is in use."""
        new = 2 if q else 1
        if new == self.direct_input:
            return True
        self.direct_input = new
        if self.mode != 0:
            return self._set_mode(new)
        return True

    def sample_rates(self):
        return list(RTL_RATES)

    def set_sample_rate(self, rate):
        return self.lib.rtlsdr_set_sample_rate(self.dev, int(rate)) == 0

    def configure(self, args):
        self.direct_input = 2 if args.direct == "q" else 1
        self.offset = args.offset == "on"
        mode = getattr(args, "iq_correct", "auto")
        self.set_iq_correct(mode == "on" or (mode == "auto" and self.tuner_kind == 1))
        self.lib.rtlsdr_set_freq_correction(self.dev, args.ppm)
        self.lib.rtlsdr_set_agc_mode(self.dev, 0)         # the RTL2832U's digital AGC stays off
        if args.gain == "auto":
            self.lib.rtlsdr_set_tuner_gain_mode(self.dev, 0)
        else:
            want = round(float(args.gain) * 10)
            if want not in self.gains:
                sys.exit(f"--gain {args.gain} not supported; this tuner has: "
                         + ", ".join(f"{g / 10:g}" for g in self.gains))
            self.lib.rtlsdr_set_tuner_gain_mode(self.dev, 1)
            self.lib.rtlsdr_set_tuner_gain(self.dev, want)

    def start(self, ring):
        self.ring = ring
        if self._rx is None:
            self._rx = _Samples(ring, self.iq)            # the callback object lives for the whole run
        self._rx.ring = ring
        if self._thread is None or not self._thread.is_alive():
            self.lib.rtlsdr_reset_buffer(self.dev)
            self._thread = threading.Thread(target=self._read, daemon=True)
            self._thread.start()
        return True

    def _read(self):
        # Blocks until rtlsdr_cancel_async(); the callback runs on this thread.
        self.lib.rtlsdr_read_async(self.dev, self._rx.cb, None, 0, 0)

    def _halt(self):
        if self._thread is not None:
            self.lib.rtlsdr_cancel_async(self.dev)
            self._thread.join(timeout=5)
            self._thread = None

    def stop(self):
        self._halt()

    def _set_mode(self, mode):
        """Switch between tuner and direct sampling. Streaming is restarted if it was running."""
        running = self._thread is not None
        if running:
            self._halt()
        if self.lib.rtlsdr_set_direct_sampling(self.dev, mode) != 0:
            return False
        self.lib.rtlsdr_set_offset_tuning(self.dev, 1 if (mode == 0 and self.offset) else 0)
        self.iq.reset()                                   # the imbalance differs between the two inputs
        self.mode = mode
        return self.start(self.ring) if running else True

    def set_freq(self, hz):
        if not self.can_tune(hz):
            return False
        mode = 0 if hz >= self.tuner_min else self.direct_input
        if mode != self.mode and not self._set_mode(mode):
            return False
        return self.lib.rtlsdr_set_center_freq(self.dev, int(hz)) == 0

    @property
    def iq_correct(self):
        return self.iq.enabled

    def set_iq_correct(self, on):
        self.iq.enabled = bool(on)
        return True

    def is_low_if(self):
        return False        # offset tuning keeps the wanted signal at the display centre

    def close(self):
        self._halt()
        self.lib.rtlsdr_close(self.dev)
