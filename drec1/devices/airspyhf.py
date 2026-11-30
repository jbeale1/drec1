"""Airspy HF+ driver: a ctypes binding to libairspyhf, with the USB sample callback."""

import ctypes
import ctypes.util
import os
import sys

import numpy as np

from drec1.devices.base import Found, SdrDevice


class Transfer(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_void_p),
        ("ctx", ctypes.c_void_p),
        ("samples", ctypes.POINTER(ctypes.c_float)),  # interleaved re, im
        ("sample_count", ctypes.c_int),               # complex samples
        ("dropped_samples", ctypes.c_uint64),
    ]


SAMPLE_CB_T = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(Transfer))


def load_lib():
    if sys.platform == "win32":
        # Python 3.8+ does not search the script folder for a DLL's own dependencies, so add it.
        # The folder is the one holding drec1.py, which is beside the drec1 package.
        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        os.add_dll_directory(here)
        name = os.path.join(here, "airspyhf.dll")
    else:
        name = ctypes.util.find_library("airspyhf") or "libairspyhf.so.0"
    lib = ctypes.CDLL(name)
    dev_t = ctypes.c_void_p
    sigs = {
        "airspyhf_open": ([ctypes.POINTER(dev_t)], ctypes.c_int),
        "airspyhf_close": ([dev_t], ctypes.c_int),
        "airspyhf_start": ([dev_t, SAMPLE_CB_T, ctypes.c_void_p], ctypes.c_int),
        "airspyhf_stop": ([dev_t], ctypes.c_int),
        "airspyhf_is_low_if": ([dev_t], ctypes.c_int),
        "airspyhf_get_samplerates": ([dev_t, ctypes.POINTER(ctypes.c_uint32),
                                      ctypes.c_uint32], ctypes.c_int),
        "airspyhf_set_freq": ([dev_t, ctypes.c_uint32], ctypes.c_int),
        "airspyhf_set_samplerate": ([dev_t, ctypes.c_uint32], ctypes.c_int),
        "airspyhf_set_hf_agc": ([dev_t, ctypes.c_uint8], ctypes.c_int),
        "airspyhf_set_hf_agc_threshold": ([dev_t, ctypes.c_uint8], ctypes.c_int),
        "airspyhf_set_hf_att": ([dev_t, ctypes.c_uint8], ctypes.c_int),
        "airspyhf_set_hf_lna": ([dev_t, ctypes.c_uint8], ctypes.c_int),
    }
    for fname, (argtypes, restype) in sigs.items():
        fn = getattr(lib, fname)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


def get_sample_rates(lib, dev):
    """Query the device's supported sample rates (two-call pattern, as in airspyhf_rx.c)."""
    n = ctypes.c_uint32(0)
    if lib.airspyhf_get_samplerates(dev, ctypes.byref(n), 0) != 0 or n.value == 0:
        sys.exit("airspyhf_get_samplerates() failed")
    buf = (ctypes.c_uint32 * n.value)()
    if lib.airspyhf_get_samplerates(dev, buf, n.value) != 0:
        sys.exit("airspyhf_get_samplerates() failed")
    return [int(v) for v in buf]


class Receiver:
    """Turns each USB transfer into complex samples pushed onto the ring."""

    def __init__(self, ring):
        self.ring = ring
        # Keep a reference to the ctypes callback object for the whole run.
        self.cb = SAMPLE_CB_T(self._on_samples)

    def _on_samples(self, tp):
        try:
            t = tp.contents
            n = t.sample_count
            if n > 0:
                floats = np.ctypeslib.as_array(t.samples, shape=(2 * n,))
                self.ring.push(floats.view(np.complex64))   # copies the data
            self.ring.dropped = t.dropped_samples
        except Exception:
            return -1       # stop streaming on error
        return 0


class AirspyHF(SdrDevice):
    name = "Airspy HF+"
    freq_ranges_hz = ((9e3, 31e6), (60e6, 260e6))
    range_label = "9 kHz-31 MHz or 60-260 MHz"

    @classmethod
    def add_arguments(cls, ap):
        ap.add_argument("-g", "--agc", choices=["on", "off"], default="on")
        ap.add_argument("-l", "--agc-threshold", choices=["low", "high"], default="low")
        ap.add_argument("-t", "--att", type=int, default=0,
                        help="HF attenuator 0..8, 6 dB steps (AGC off only)")
        ap.add_argument("-m", "--lna", choices=["on", "off"], default="off")

    @classmethod
    def check_args(cls, ap, args):
        if not 0 <= args.att <= 8:
            ap.error("--att must be 0..8")

    @classmethod
    def find(cls):
        cls.load_error = None
        try:
            lib = load_lib()
        except OSError as e:
            cls.load_error = f"{e} (put airspyhf.dll beside drec1.py)"
            return []
        if not hasattr(lib, "airspyhf_list_devices"):
            return []
        lib.airspyhf_list_devices.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
        lib.airspyhf_list_devices.restype = ctypes.c_int
        n = lib.airspyhf_list_devices(None, 0)
        if n <= 0:
            return []
        serials = (ctypes.c_uint64 * n)()
        n = lib.airspyhf_list_devices(serials, n)
        found = []
        for i in range(max(n, 0)):
            sn = f"{serials[i]:016X}"
            # With one device, open it exactly as before (no serial number needed); the serial is only
            # used to tell several devices apart.
            selector = serials[i] if n > 1 else None
            found.append(Found("airspyhf", cls, f"Airspy HF+  serial {sn}", sn, i, selector))
        return found

    def __init__(self, selector=None):
        super().__init__()
        self.lib = load_lib()
        self.dev = ctypes.c_void_p()
        self._rx = None
        # selector is a serial number (int) from find(). Libraries without airspyhf_open_sn open the first device.
        if selector is not None and hasattr(self.lib, "airspyhf_open_sn"):
            self.lib.airspyhf_open_sn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64]
            self.lib.airspyhf_open_sn.restype = ctypes.c_int
            rc = self.lib.airspyhf_open_sn(ctypes.byref(self.dev), ctypes.c_uint64(selector))
        else:
            rc = self.lib.airspyhf_open(ctypes.byref(self.dev))
        if rc != 0:
            sys.exit("airspyhf_open() failed" + ("" if selector is None else f" (serial {selector:016X})"))

    def sample_rates(self):
        return get_sample_rates(self.lib, self.dev)

    def set_sample_rate(self, rate):
        return self.lib.airspyhf_set_samplerate(self.dev, rate) == 0

    def configure(self, args):
        self.agc_on = args.agc == "on"
        self.agc_threshold = args.agc_threshold
        self.att = args.att
        self.lna = args.lna
        self.lib.airspyhf_set_hf_agc(self.dev, 1 if self.agc_on else 0)
        if self.agc_on:
            self.lib.airspyhf_set_hf_agc_threshold(self.dev, 1 if self.agc_threshold == "high" else 0)
        else:
            self.lib.airspyhf_set_hf_att(self.dev, self.att)
        self.lib.airspyhf_set_hf_lna(self.dev, 1 if self.lna == "on" else 0)

    def set_agc(self, on):
        """Turn AGC on or off while running. With AGC off the attenuator setting applies."""
        self.agc_on = bool(on)
        self.lib.airspyhf_set_hf_agc(self.dev, 1 if self.agc_on else 0)
        if self.agc_on:
            self.lib.airspyhf_set_hf_agc_threshold(self.dev, 1 if self.agc_threshold == "high" else 0)
        else:
            self.lib.airspyhf_set_hf_att(self.dev, self.att)

    @property
    def gain_label(self):
        """Gain settings as they are now, for the spur map's gain check."""
        if self.agc_on:
            return f"agc on {self.agc_threshold} att {self.att} lna {self.lna}"
        return f"agc off att {self.att} lna {self.lna}"

    def start(self, ring):
        self.ring = ring
        if self._rx is None:
            self._rx = Receiver(ring)           # the callback object lives for the whole run
        return self.lib.airspyhf_start(self.dev, self._rx.cb, None) == 0

    def stop(self):
        self.lib.airspyhf_stop(self.dev)

    def set_freq(self, hz):
        return self.lib.airspyhf_set_freq(self.dev, int(hz)) == 0

    def is_low_if(self):
        return self.lib.airspyhf_is_low_if(self.dev) == 1

    def close(self):
        self.lib.airspyhf_stop(self.dev)
        self.lib.airspyhf_close(self.dev)
