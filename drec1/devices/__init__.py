"""Receiver drivers, selected with --device. To add a receiver, write a module with an SdrDevice
subclass (see base.py) and list it in DEVICES."""

from drec1.devices.airspyhf import AirspyHF
from drec1.devices.rtlsdr import RtlSdr

DEVICES = {"airspyhf": AirspyHF, "rtlsdr": RtlSdr}
DEFAULT_DEVICE = "airspyhf"     # used when no receiver is found, so the usual open error is shown


def find_receivers(driver="auto"):
    """Receivers found by the drivers: all of them for "auto", or just one driver's."""
    keys = sorted(DEVICES) if driver == "auto" else [driver]
    found = []
    for key in keys:
        found.extend(DEVICES[key].find())
    return found
