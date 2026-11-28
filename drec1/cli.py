"""drec1: live spectrum and waterfall with FT8/FT4 decoding for an SDR receiver.

Live spectrum + waterfall with live FT8 decoding via WSJT-X's jt9. Receivers: Airspy HF+ and
RTL-SDR (E4000 and R820T tuners). Other receivers are added under drec1/devices/ (see base.py).

Requires: numpy, scipy, PySide6, pyqtgraph, the receiver's library (libairspyhf for the Airspy
HF+, librtlsdr for RTL-SDR), and jt9 on PATH.
Decoder WAV files are written to /dev/shm and deleted after each decode.
Decodes are appended to ALL.TXT in the current directory and shown in a pane at the
bottom of the window, or in a separate window after "Pop out".

A WWV timing mode logs the clock offset of the receiver and the carrier frequency,
and reads the WWV 100 Hz timecode to get date/time (if reception quality allows).
There is also a morse decode mode (not above 22 wpm though).

FM mode decodes Morse sent as a 400 Hz FM tone keyed on a carrier, from the sidebands of the
carrier. Output goes to the decodes pane and to FM.TXT in the current directory.

Track mode follows every signal on screen and logs each transmission: start, length,
gap since the same frequency last went quiet (turnaround), level and width. Output goes
to the decodes pane and to track_YYYYmmdd_HHMMSS.csv in the current directory.

The Settings menu holds raw/SNR display, time average and the FFT size. Changing the FFT
size takes effect at once; the waterfall and background average start again.

-J.Beale N8JUF  27-Nov-2026

Examples:
    ./drec1.py --list                       # receivers found, and their --device/--serial/--index
    ./drec1.py                              # 14.074 MHz, 14074-14077 kHz, default rate of the receiver
    ./drec1.py -f 14.074 --span 3 --rate 192000
    ./drec1.py --device rtlsdr --serial 99911353 -f 7.074
    ./drec1.py --device rtlsdr --index 0 -f 7.074 --gain 30
    ./drec1.py --no-decode                  # display only
"""
import argparse
import os
import shutil
import sys
import tempfile

from PySide6 import QtWidgets

from drec1 import VERSION
from drec1.devices import DEFAULT_DEVICE, DEVICES, find_receivers
from drec1.dsp.analyzer import Analyzer
from drec1.dsp.ring import RingBuffer
from drec1.gui.main_window import MainWindow
from drec1.gui.picker import pick_device
from drec1.settings import load_settings

DEFAULT_FREQ_MHZ = 14.074
DEFAULT_LO_KHZ = 14074.0        # default display window when no display option is given
DEFAULT_HI_KHZ = 14077.0
DEFAULT_NFFT = 131072
RING_SECONDS = 17               # ring must hold a full 15 s FT8 slot plus margin
DRIVER_CHOICES = ["auto"] + sorted(DEVICES)


def print_receivers(found):
    for key, cls in sorted(DEVICES.items()):
        if cls.load_error:
            print(f"[{key}] library not loaded: {cls.load_error}")
    if not found:
        print("No receivers found.")
        return
    for f in found:
        print(f"[{f.driver}] {f.label}")
    print("Use --device NAME, and --serial or --index (with --device) to pick one.")


def choose_receiver(pre, pre_args):
    """Return (driver class, selector, QApplication or None) for the receiver to open. Several
    matches open a dialog; a missing device falls back to the default driver, which then reports
    its usual open error."""
    if pre_args.index is not None and pre_args.device == "auto":
        pre.error("--index needs --device, because indexes are counted per driver")
    found = find_receivers(pre_args.device)
    if not found:
        return DEVICES[DEFAULT_DEVICE if pre_args.device == "auto" else pre_args.device], None, None
    cands = [f for f in found
             if (pre_args.index is None or f.index == pre_args.index)
             and (pre_args.serial is None or f.serial.upper() == pre_args.serial.upper())]
    if not cands:
        print_receivers(found)
        sys.exit("no receiver matches --serial/--index")
    if len(cands) == 1:
        return cands[0].cls, cands[0].selector, None
    app = QtWidgets.QApplication(sys.argv)
    chosen = pick_device(cands)
    if chosen is None:
        sys.exit("no receiver chosen")
    return chosen.cls, chosen.selector, app


def main():
    # The receiver is chosen first, because each driver adds its own options to the parser
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--device", default="auto", choices=DRIVER_CHOICES)
    pre.add_argument("--serial", default=None)
    pre.add_argument("--index", type=int, default=None)
    pre.add_argument("--list", action="store_true")
    pre_args = pre.parse_known_args()[0]
    if pre_args.list:
        print_receivers(find_receivers(pre_args.device))
        return
    dev_cls, selector, app = choose_receiver(pre, pre_args)

    ap = argparse.ArgumentParser(description="Live spectrum/waterfall with FT8/FT4 decoding for SDR receivers")
    ap.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    ap.add_argument("--device", default=pre_args.device, choices=DRIVER_CHOICES,
                    help="receiver driver: auto picks the one connected (dialog if several) (default auto)")
    ap.add_argument("--serial", default=None, help="serial number of the receiver to use")
    ap.add_argument("--index", type=int, default=None,
                    help="index of the receiver among those of its driver (needs --device)")
    ap.add_argument("--list", action="store_true", help="list the receivers found and exit")
    ap.add_argument("-f", "--freq", type=float, default=None,
                    help=f"tuning frequency in MHz (default: --center, or {DEFAULT_FREQ_MHZ})")
    ap.add_argument("-c", "--center", type=float, default=None,
                    help="display center frequency in MHz (default: tuning frequency)")
    ap.add_argument("--span", type=float, default=None,
                    help="display width in kHz, centered on --center "
                         "(default: full bandwidth at the chosen rate)")
    ap.add_argument("--lo", type=float,
                    help="display lower edge, absolute kHz (alternative to --center/--span)")
    ap.add_argument("--hi", type=float, help="display upper edge, absolute kHz")
    ap.add_argument("--rate", type=int, default=None,
                    help=f"sample rate in S/s; must be one the device reports "
                         f"(default {dev_cls.default_rate} for this receiver)")
    ap.add_argument("--nfft", type=int, default=None,
                    help=f"FFT size, power of 2 (default {DEFAULT_NFFT} resolves FT8 tones at 192 kS/s)")
    ap.add_argument("--vmin", type=float,
                    help="colour scale minimum in dB (give with --vmax to fix the scale)")
    ap.add_argument("--vmax", type=float, help="colour scale maximum in dB")
    ap.add_argument("--compress", type=float, default=6.0,
                    help="compression scale in dB above the colour top "
                         "(0 = linear; larger = less compression)")
    ap.add_argument("--jt9", default="jt9", help="path to the jt9 decoder (default: jt9 on PATH)")
    shm_default = ("/dev/shm/drec1_ft8" if os.path.isdir("/dev/shm")
                   else os.path.join(tempfile.gettempdir(), "drec1_ft8"))
    ap.add_argument("--shm-dir", default=shm_default,
                    help=f"directory for temporary decoder WAVs (default {shm_default})")
    ap.add_argument("--no-decode", action="store_true", help="start with FT8 decoding off")
    dev_cls.add_arguments(ap)
    args = ap.parse_args()

    # Saved frequency and window are used unless one was given on the command line; --nfft falls back
    # to the saved size. Mode and display settings are applied once the window exists.
    saved = load_settings()

    def saved_num(key):
        v = saved.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    window_given = any(v is not None for v in (args.freq, args.center, args.span, args.lo, args.hi))
    if not window_given:
        args.freq = saved_num("frequency_mhz")
        args.center = saved_num("center_mhz")
        args.span = saved_num("span_khz")
    if args.nfft is None:
        n = int(saved_num("fft_size") or 0)
        args.nfft = n if n >= 256 and n & (n - 1) == 0 else DEFAULT_NFFT

    freq_given = args.freq is not None
    if args.freq is None:
        args.freq = args.center if args.center is not None else DEFAULT_FREQ_MHZ
    center_mhz = args.center if args.center is not None else args.freq

    # With no tuning or display options at all, use the default 14074-14077 kHz window.
    if not freq_given and all(v is None for v in (args.center, args.span, args.lo, args.hi)):
        args.lo, args.hi = DEFAULT_LO_KHZ, DEFAULT_HI_KHZ

    if not dev_cls.in_range(args.freq * 1e6):
        ap.error(f"frequency must be {dev_cls.range_label}")
    if args.nfft < 256 or args.nfft & (args.nfft - 1):
        ap.error("--nfft must be a power of 2, at least 256")
    dev_cls.check_args(ap, args)
    if (args.vmin is None) != (args.vmax is None):
        ap.error("--vmin and --vmax must be given together")
    if (args.lo is None) != (args.hi is None):
        ap.error("--lo and --hi must be given together")
    if args.lo is not None and (args.center is not None or args.span is not None):
        ap.error("use either --lo/--hi or --center/--span, not both")
    if args.lo is not None and args.hi <= args.lo:
        ap.error("--hi must be greater than --lo")

    # Decoder prerequisites
    decode_ok = True
    if shutil.which(args.jt9) is None:
        print(f"warning: decoder '{args.jt9}' not found; FT8 decoding disabled", file=sys.stderr)
        decode_ok = False
    try:
        os.makedirs(args.shm_dir, exist_ok=True)
    except OSError as e:
        print(f"warning: cannot use {args.shm_dir} ({e}); FT8 decoding disabled", file=sys.stderr)
        decode_ok = False
    all_txt = os.path.join(os.getcwd(), "ALL.TXT")

    dev = dev_cls(selector)             # opens the receiver; exits with a message if that fails
    try:
        if not dev.can_tune(args.freq * 1e6):      # the exact limits, which may depend on the tuner
            ap.error(f"frequency must be {dev.range_label}")
        rates = dev.sample_rates()
        rate = args.rate if args.rate is not None else (
            dev.default_rate if dev.default_rate in rates else max(rates))
        if rate not in rates:
            ap.error(f"--rate {rate} not supported; device reports {sorted(rates)}")

        tune_hz = round(args.freq * 1e6)
        if args.lo is not None:
            span_hz = (args.hi - args.lo) * 1e3
            disp_off = (args.lo + args.hi) / 2 * 1e3 - tune_hz
        else:
            span_khz = args.span if args.span is not None else rate / 1e3
            span_hz = span_khz * 1e3
            disp_off = round(center_mhz * 1e6) - tune_hz
        if not (0 < span_hz <= rate):
            ap.error(f"span must be between 0 and {rate / 1e3:g} kHz at this rate")
        if not (disp_off - span_hz / 2 < rate / 2 and disp_off + span_hz / 2 > -rate / 2):
            ap.error("display window does not overlap the receiver bandwidth")

        if not dev.set_sample_rate(rate):
            sys.exit(f"set_sample_rate({rate}) failed")
        dev.configure(args)

        ring = RingBuffer(int(RING_SECONDS * rate))
        if not dev.start(ring):
            sys.exit("start() failed")
        if not dev.set_freq(tune_hz):
            sys.exit("set_freq() failed")
        low_if = dev.is_low_if()

        an = Analyzer(ring, rate, args.nfft)
        if app is None:
            app = QtWidgets.QApplication(sys.argv)
        win = MainWindow(an, dev, ring, low_if,
                         title=f"{dev.name}  {args.freq:.6f} MHz",
                         tune_hz=tune_hz, disp_off=disp_off, span_hz=span_hz,
                         jt9_path=args.jt9, shm_dir=args.shm_dir, all_txt=all_txt,
                         decode_ok=decode_ok, decode_start=not args.no_decode,
                         vmin=args.vmin, vmax=args.vmax, compress=args.compress)
        win.show()
        if saved:
            win.apply_settings(saved, decode_ok and not args.no_decode)
        app.exec()
    finally:
        dev.close()


if __name__ == "__main__":
    main()
