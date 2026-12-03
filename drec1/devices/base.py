"""Interface between drec1 and a receiver. The GUI and DSP code only use these methods. Each driver
module subclasses SdrDevice and is listed in drec1/devices/__init__.py."""

from dataclasses import dataclass


@dataclass
class Found:
    """A receiver seen by a driver's find(), before it is opened."""
    driver: str             # registry key, e.g. "rtlsdr"
    cls: type               # the driver class
    label: str              # text for the list and the picker
    serial: str             # serial number as text, or "" if the device has none
    index: int              # position among this driver's devices
    selector: object        # passed to the driver's __init__ to open this device


class SdrDevice:
    name = "SDR"                    # shown in the window title
    freq_ranges_hz = ()             # tunable ranges as (low, high) pairs, Hz
    range_label = ""                # the same ranges as text, for error messages
    default_rate = 192_000          # sample rate used when --rate is not given
    load_error = None               # set by find() when the library could not be loaded

    def __init__(self, selector=None):
        self.ring = None            # sample buffer given to start()

    # ---- discovery: classmethods, called before any device is opened
    @classmethod
    def find(cls):
        """Return a list of Found for the devices this driver can open. An empty list when the
        driver's library is missing or no device is connected."""
        return []

    # ---- command line: classmethods, called before the device is opened
    @classmethod
    def add_arguments(cls, ap):
        """Add the driver's own options to the argument parser."""

    @classmethod
    def check_args(cls, ap, args):
        """Call ap.error() for a bad value of one of the driver's options."""

    @classmethod
    def in_range(cls, hz):
        """Whether hz may be tuned, using the widest limits the driver can have. Before the device
        is opened this is the only test available; can_tune() is the exact one."""
        return any(lo <= hz <= hi for lo, hi in cls.freq_ranges_hz)

    # ---- after the device is opened
    def can_tune(self, hz):
        """Whether this particular device can be tuned to hz."""
        return any(lo <= hz <= hi for lo, hi in self.freq_ranges_hz)

    def sample_rates(self):
        """Sample rates the device supports, in S/s."""
        raise NotImplementedError

    def set_sample_rate(self, rate):
        raise NotImplementedError

    def configure(self, args):
        """Apply the driver's own options from the command line."""

    def start(self, ring):
        """Stream samples into ring (a RingBuffer) until stop(). Returns True on success."""
        raise NotImplementedError

    def resume(self):
        """Restart streaming after stop(), into the ring given to start()."""
        return self.start(self.ring)

    def stop(self):
        raise NotImplementedError

    has_direct_input = False            # True if the receiver can choose the I or Q input for direct sampling

    def set_direct_input(self, q):
        """Choose the Q input (True) or the I input (False) for direct sampling. False if not supported."""
        return False

    def set_freq(self, hz):
        raise NotImplementedError

    def is_low_if(self):
        raise NotImplementedError

    def close(self):
        """Stop streaming and release the device."""
        raise NotImplementedError
