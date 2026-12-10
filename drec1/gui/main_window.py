"""Main window: spectrum, waterfall, controls, and the mode, decoding and recording logic."""

import csv
import json
import math
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from drec1 import VERSION
from drec1.dsp.monitor import MON_AUDIO, MON_LOG, Monitor
from drec1.dsp.chanscan import CHAN_LIST, CHAN_LOG, ChannelScan, read_scan_list
from drec1.dsp.morse import CW_SPAN_KHZ, CwDecoder, FmDecoder, cw_line, fm_lines
from drec1.dsp.record import AUD_RATE, IQ_POST_S, IQ_PRE_S, AudioRecorder, IqRecorder
from drec1.dsp.spurmap import (
    SPUR_BAND_HI_HZ, SPUR_BAND_LO_HZ, SPUR_DWELL_S, SPUR_FILE, SPUR_LOG, SPUR_NFFT, SPUR_SETTLE_S, SpurSweep,
    load_map, save_map, spur_lines, sweep_centres,
)
from drec1.dsp.speaker import AUD_RATE as SPK_RATE, Speaker
from drec1.dsp.drift import DRIFT_CSV_FIELDS, DRIFT_MARGIN_DB, DriftTracker, carrier_snr_db, dominant_peak
from drec1.dsp.track import TRACK_CSV_FIELDS, TrackDetector, track_csv_row, track_line
from drec1.dsp.txtest import tx_line, tx_noise_line
from drec1.dsp.wwv import (
    WWV_DEFAULT_MHZ,
    WWV_FREQS_MHZ,
    WWV_SPAN_KHZ,
    WwvMonitor,
    write_wwv_capture,
    wwv_line,
    wwv_ms,
)
from drec1.fsk16.monitor import FSK_SPAN_KHZ, FskMonitor, fsk_line
from drec1.ft8.decode import FT8_AUDIO_MAX_SPAN, MODES, run_decode
from drec1.ft8.messages import MY_GRID, grid_distance_miles, report_to
from drec1.gui.decodes import DecodeBridge, DecodePopout, DecodeWindow
from drec1.gui.drift_window import DriftWindow
from drec1.gui.fm_plot import FmLevelPlot
from drec1.gui.spur_window import SpurMapWindow
from drec1.gui.stats import StatsWindow
from drec1.gui.widgets import AudioOffsetAxis, FreqEntry, UtcSecondsAxis
from drec1.gui.wwv_window import WwvStatsWindow
from drec1.settings import SETTINGS_NAME


NFFT_CHOICES = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]   # Settings > FFT size

HEADROOM_DB = 40.0              # colour range above the calibrated top

SETTLE_S = 0.25                 # discard samples after a retune

LEVELS_MIN_ROWS = 10            # waterfall rows needed before colour levels are fixed

DECODE_PANE_HEIGHT = 170        # initial height of the docked decodes pane, px

RATE_WINDOW_S = 15 * 60         # decode-rate window: most recent 15 minutes

RATE_MIN_SPAN_S = 60.0          # below this much elapsed time the rate is shown as "--"

DRIFT_CSV_STEP_S = 30            # Drift CSV, one row per 30 s: rows at :00 and :30 of the clock
DRIFT_CSV_TOL_S = 1.5           # and only from a measurement this close to the mark
DRIFT_LINE_S = 60.0             # Drift log: carrier power and SNR are averaged over this long
FOLLOW_EDGE = 0.9               # Drift > Follow retunes the radio when the window reaches this fraction of +-rate/2
SPEC_SNAP_PX = 10               # hover readout snaps to the highest blue-trace point this close

COUNT_STRIP_W = 34              # width of the decode-count strip beside the waterfall, px

COUNT_AXIS_H = 50               # height of the top and bottom axes of the waterfall column, px

SPAN_PRESETS = [
    ("100 Hz", 0.1),
    ("500 Hz", 0.5),
    ("1 kHz", 1.0),
    ("3 kHz", 3.0),
    ("6 kHz", 6.0),
    ("12 kHz", 12.0),
    ("20 kHz", 20.0),
    ("100 kHz", 100.0),
    ("350 kHz", 350.0),
]

BANDS = [
    # (name, standard FT8 dial MHz, standard FT4 dial MHz or None); 6 m is left out
    # because it is outside the tuning range check
    ("160 m", 1.840, None), ("80 m", 3.573, 3.575), ("60 m", 5.357, None),
    ("40 m", 7.074, 7.0475), ("30 m", 10.136, 10.140), ("20 m", 14.074, 14.080),
    ("17 m", 18.100, 18.104), ("15 m", 21.074, 21.140), ("12 m", 24.915, 24.919),
    ("10 m", 28.074, 28.180), ("2 m", 144.174, 144.170),
]

# Band limits in MHz (standard band plan), so the band box shows the band the tuning lies in
BAND_EDGES_MHZ = {
    "160 m": (1.800, 2.000), "80 m": (3.500, 4.000), "60 m": (5.330, 5.410),
    "40 m": (7.000, 7.300), "30 m": (10.100, 10.150), "20 m": (14.000, 14.350),
    "17 m": (18.068, 18.168), "15 m": (21.000, 21.450), "12 m": (24.890, 24.990),
    "10 m": (28.000, 29.700), "2 m": (144.000, 148.000),
}

BAND_SPAN_KHZ = 3.0             # display width when a band is selected, as at startup

BAND_SPAN_OVERRIDE_KHZ = {"2 m": 100.0}   # bands that need a wider display when selected

MARK_RGBA_CQ = (183, 65, 14, 255)               # rust red: not a viridis colour

MARK_RGBA_OTHER = (130, 130, 130, 255)

SLOT_LINE_RGBA = (90, 200, 255, 255)           # slot boundary lines, drawn with Mark on

NOISE_REPORT_S = 600            # noise stats are logged on UTC multiples of this


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, an, radio, ring, low_if, title, tune_hz, disp_off, span_hz,
                 jt9_path, shm_dir, all_txt, decode_ok, decode_start,
                 vmin=None, vmax=None, compress=6.0):
        super().__init__()
        self.an, self.radio, self.ring = an, radio, ring
        self.rate = an.rate
        self.compress = compress
        self.low_if = low_if
        self.tune_hz = tune_hz          # hardware tuning frequency, Hz
        self.disp_off = disp_off        # display centre relative to tuning, Hz
        self.dial_off = 0.0             # dial relative to the hardware tuning, Hz: moved by Drift > Follow
        self.tune_place = "free"        # "free", "centre" (display centre on the tuning) or "left" (tuning at the left edge)
        self.span_hz = span_hz          # display width, Hz
        self.jt9_path = jt9_path
        self.shm_dir = shm_dir
        self.all_txt = all_txt
        self.cfg_version = 0            # bumped on retune/span change
        self.cur_slot = None            # (boundary_time, sample_index, cfg_version)
        self.paused = False             # True: receiver stopped, display frozen
        self.newest_wall = time.time()  # wall-clock time of the newest waterfall row (UTC axis origin)
        self.clock_sec = -1             # whole second last shown in the UTC clock
        self.clock_min = -1             # UTC minute last shown on the waterfall
        self.noise_blk = 0
        self.blue_mode = "avg"          # blue trace: "avg" (15 s average), "peak", "txskip" or "off" (hidden)
        self.spec_y = None              # raw-mode spectrum y range currently set, (lo, hi) dB
        self.decoding = False
        self.decode_times = deque()     # slot start times of decodes in the rate window
        self.decode_t0 = None           # when decoding was switched on; None while off
        self.mode = None                # "FT8", "FT4", or None for decoding off
        self.manual_tuned = False       # True once the user has retuned or changed the span
        self.wwv_on = False             # WWV timing mode: tuned to a WWV frequency, decoding off
        self.wwv = None                 # WwvMonitor while wwv_on
        self.cw_on = False              # CW decode mode: 3 kHz window, Morse decoding on
        self.cw = None                  # CwDecoder or FmDecoder while cw_on
        self.fm_plot = None             # FmLevelPlot window, shown while in FM mode
        self.cw_kind = "CW"             # "CW" or "FM": which decoder self.cw is
        self.cw_txt = os.path.join(os.path.dirname(os.path.abspath(all_txt)), "CW.TXT")
        self.fm_txt = os.path.join(os.path.dirname(os.path.abspath(all_txt)), "FM.TXT")
        self.fsk = None                 # FskMonitor while in FSK16 mode
        self.fsk_txt = os.path.join(os.path.dirname(os.path.abspath(all_txt)), "FSK16.TXT")
        self.onset_log_on = False       # write the onset CSV (debugging); set from the WWV window
        self.wwv_mhz = WWV_DEFAULT_MHZ  # WWV frequency last chosen from the menu
        self.track_on = False           # Track mode: one line per transmission, logged to CSV
        self.drift = None               # DriftTracker while in Drift mode
        self.drift_win = None           # DriftWindow, made on first use
        self.drift_file = None          # CSV of this Drift session, one row per measurement
        self.drift_writer = None
        self.drift_min = None           # UTC minute of the last Drift line in the decodes pane
        self.drift_shown = 0.0          # time of the last readout update
        self.drift_lvl = deque()        # (epoch, carrier power, SNR) per measurement, linear, for the minute lines
        self.drift_mark = None          # next 30 s wall-clock mark for the CSV, epoch
        self.drift_prev_row = None      # (epoch, row) of the last measurement before that mark
        self.trk = None                 # TrackDetector while track_on
        self.trk_n = 0                  # transmissions logged in this Track session
        self.trk_path = None            # CSV file of this Track session
        self.trk_file = None
        self.trk_writer = None
        self.iq = None                  # IqRecorder while Settings > Record IQ on signal is on
        self.iq_pre_s = IQ_PRE_S        # seconds recorded before the signal starts (Settings > Record IQ timing)
        self.iq_post_s = IQ_POST_S      # seconds recorded after the signal drops back to background
        self.aud = None                 # AudioRecorder while Settings > Record audio on signal is on
        self.monitor = None             # Monitor while Settings > Monitor 144-148 MHz is on
        self.mon_aud = None             # AudioRecorder the monitor records its audio with
        self.mon_home = None            # dial frequency to return to when the monitor stops
        self.mon_agc_prev = None        # AGC state to restore when the monitor stops
        self._mon_txt = ""              # status text last shown for the monitor
        self.chscan = None              # ChannelScan while Settings > Channel scan is on
        self.chs_aud = None             # AudioRecorder the channel scan records with
        self.chs_home = None            # dial frequency to return to when the channel scan stops
        self.chs_agc_prev = None        # AGC state to restore when the channel scan stops
        self._chs_txt = ""              # status text last shown for the channel scan

        # Decode marks are drawn into the waterfall's own pixel buffer. Each mark records the
        # sample range of its slot, so it scrolls on the same clock as the waterfall rows.
        self.marks = []                 # [{"s0", "s1", "cq", "x0", "w"}]
        self.show_marks = True
        self.grids = {}                 # session: callsign -> last grid square heard from it
        self.stats = {}                 # callsign -> running packet totals, for the Stats window
        self.stats_mode = None          # mode the stats were gathered in: "FT8", "FT4" or None
        self.ov = None                  # overlay codes, same shape as wf: 0 none, 1 other, 2 CQ
        self.newest_s = None            # sample index of the newest waterfall row's start
        self.dirty = False              # set when the image needs rebuilding

        self.levels = (vmin, vmax) if (vmin is not None and vmax is not None) else None
        self.fixed_levels = self.levels     # user-given colour range, in SNR units
        self.rows = 0
        self.valid_rows = 0
        self.wf = None

        self.slot_counts = []           # [{"s0", "s1", "n", "item"}] decode count per slot, for the strip
        self.bridge = DecodeBridge()
        self.bridge.decode.connect(self._on_decode)
        self.bridge.status.connect(self._on_decode_status)
        self.bridge.done.connect(self._on_decode_done)
        self.bridge.count.connect(self._on_slot_count)

        self.spec = pg.PlotWidget(title="Spectrum")
        self.spec.setLabel("left", "SNR", units="dB")
        self.spec.setLabel("bottom", "Frequency", units="kHz")
        self.spec.getAxis("bottom").enableAutoSIPrefix(False)
        self.spec.setYRange(-5, 40, padding=0)
        self.spec.addLegend(offset=(-10, 10))
        self.spec_curve = self.spec.plot(pen="y", name="Live")
        self.spec_avg_curve = self.spec.plot(pen=pg.mkPen((0, 200, 255), width=2),
                                             name="15 s average")

        self.wf_plot = pg.PlotWidget(axisItems={"top": AudioOffsetAxis(),
                                                "left": UtcSecondsAxis(lambda: self.newest_wall)})
        self.wf_plot.setLabel("bottom", "Frequency", units="kHz")
        self.row_s = an.hop / self.rate             # seconds per waterfall row
        self.wf_plot.setLabel("left", "Seconds past UTC minute")
        self.wf_plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.off_axis = self.wf_plot.getAxis("top")
        self.wf_plot.setLabel("top", "Audio offset", units="Hz")
        self.wf_plot.showAxis("top")
        self.wf_plot.setXLink(self.spec)
        self.wf_plot.setMouseEnabled(x=False, y=False)
        self.img = pg.ImageItem()
        self.wf_plot.addItem(self.img)
        # UTC HH:MM sits in the empty top-left corner above the waterfall, level with the top axis labels
        self.utc_min_lbl = QtWidgets.QLabel("----------\n--:-- UTC", self.wf_plot)
        self.utc_min_lbl.setStyleSheet("background-color: rgba(0, 0, 0, 170); color: #e6e6e6; "
                                       "font-family: monospace; font-weight: bold; padding: 1px 4px;")
        self.utc_min_lbl.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.utc_min_lbl.adjustSize()
        self.utc_min_lbl.move(6, (COUNT_AXIS_H - self.utc_min_lbl.height()) // 2)
        self.wf_plot.getAxis("top").setHeight(COUNT_AXIS_H)
        self.wf_plot.getAxis("bottom").setHeight(COUNT_AXIS_H)
        # narrow strip right of the waterfall: one decode count per slot, scrolls with the rows
        self.count_plot = pg.PlotWidget()
        self.count_plot.setFixedWidth(COUNT_STRIP_W)
        self.count_plot.hideAxis("left")
        self.count_plot.hideAxis("right")
        self.count_plot.showAxis("top")
        self.count_plot.showAxis("bottom")
        for name in ("top", "bottom"):
            self.count_plot.getAxis(name).setStyle(showValues=False)
            self.count_plot.getAxis(name).setHeight(COUNT_AXIS_H)
        self.count_plot.setMouseEnabled(x=False, y=False)
        self.count_plot.setMenuEnabled(False)
        self.count_plot.hideButtons()
        self.count_plot.setYLink(self.wf_plot)
        self.count_plot.disableAutoRange()
        self.count_plot.setXRange(0.0, 1.0, padding=0)
        # spacer under the spectrum, so its frequency axis still lines up with the waterfall's
        self.count_spacer = QtWidgets.QWidget()
        self.count_spacer.setFixedWidth(COUNT_STRIP_W)
        self.lut_rgba = pg.colormap.get("viridis").getLookupTable(
            0.0, 1.0, 256, alpha=True, mode="byte")          # (256, 4) uint8

        # --- controls row
        self.btn_save = QtWidgets.QPushButton("Save  ▾")
        self.btn_popout = QtWidgets.QPushButton("Pop out")
        self.btn_marks = QtWidgets.QPushButton("Mark")
        self.btn_marks.setCheckable(True)
        self.btn_marks.setChecked(True)                 # on by default
        self.show_marks = True
        self.btn_calls = QtWidgets.QPushButton("Call")
        self.btn_calls.setCheckable(True)
        self.btn_calls.setChecked(True)                 # on by default, as Mark
        self.show_call = True
        # mode menu: FT8, FT4, CW, FM, FSK16, Track, a WWV submenu (frequencies, timing window, capture), Off
        self.mode_menu = QtWidgets.QMenu(self)
        self.mode_actions = {}
        for name in ("FT8", "FT4", "CW", "FM", "FSK16", "Track", "Drift"):
            a = self.mode_menu.addAction(name)
            a.setCheckable(True)
            a.triggered.connect(lambda _=False, n=name: self._on_mode_action(n))
            self.mode_actions[name] = a
        self.follow_on = True           # Drift > Follow: keep the carrier in the centre column
        self.act_follow = self.mode_menu.addAction("    Drift: follow carrier")
        self.act_follow.setCheckable(True)
        self.act_follow.setChecked(True)
        self.act_follow.toggled.connect(self._set_follow)
        if not decode_ok:
            for name in ("FT8", "FT4"):                 # both need jt9
                self.mode_actions[name].setEnabled(False)
        self.wwv_menu = self.mode_menu.addMenu("WWV")
        self.wwv_actions = []
        for name, mhz in WWV_FREQS_MHZ:
            a = self.wwv_menu.addAction(f"WWV {name}")
            a.setCheckable(True)
            a.triggered.connect(lambda _=False, m=mhz: self._enter_wwv(m))
            self.wwv_actions.append((mhz, a))
        self.wwv_menu.addSeparator()
        a_win = self.wwv_menu.addAction("Timing window...")
        a_win.triggered.connect(self.show_wwv_stats)
        a_cap = self.wwv_menu.addAction("Save 10 s capture")
        a_cap.triggered.connect(self._menu_save_capture)
        a_off = self.mode_menu.addAction("Off")
        a_off.setCheckable(True)
        a_off.triggered.connect(lambda _=False: self._on_mode_action("Off"))
        self.mode_actions["Off"] = a_off
        self.mode_btn = QtWidgets.QPushButton()
        self.mode_btn.setMenu(self.mode_menu)
        start = "FT8" if (decode_start and decode_ok) else "Off"
        self._select_mode_box(start)
        if start != "Off":
            self.mode = start
            self.decode_t0 = time.time()
        self.stats_mode = self.mode
        self.stats_secs = 0.0           # seconds spent in stats_mode before the current run
        self.stats_run_t0 = time.time() if self.mode is not None else None   # start of the current run, or None
        self.band_box = QtWidgets.QComboBox()
        self.band_box.addItem("Band...", None)
        for name, ft8_mhz, ft4_mhz in BANDS:
            self.band_box.addItem(name, (ft8_mhz, ft4_mhz))
        self.band_box.setMaxVisibleItems(self.band_box.count())     # every band shows without scrolling
        self.band_box.currentIndexChanged.connect(self.on_band)
        self.span_box = QtWidgets.QComboBox()
        for name, khz in SPAN_PRESETS:
            self.span_box.addItem(name, khz)
        self.span_box.addItem("Max", None)
        self._select_span(span_hz / 1e3)

        controls = QtWidgets.QHBoxLayout()
        self.freq_entry = FreqEntry()
        self.freq_entry.requested.connect(self.tune_to)
        controls.addWidget(self.band_box)
        controls.addWidget(self.span_box)
        self.blue_box = QtWidgets.QComboBox()
        self.blue_box.addItem("15 s average", "avg")
        self.blue_box.addItem("Peak hold", "peak")
        self.blue_box.addItem("Tx Test", "txskip")
        self.blue_box.addItem("Off", "off")
        self.blue_box.currentIndexChanged.connect(self._on_blue_mode)
        controls.addWidget(self.blue_box)
        self.btn_peak_reset = QtWidgets.QPushButton("Reset peak")
        self.btn_peak_reset.clicked.connect(self._reset_peak)
        controls.addWidget(self.btn_peak_reset)
        self.btn_pause = QtWidgets.QPushButton("Pause")
        self.btn_pause.setCheckable(True)
        self.btn_pause.toggled.connect(self._set_paused)
        controls.addWidget(self.btn_pause)
        self.btn_arm = QtWidgets.QPushButton("Arm rec")
        self.btn_arm.setCheckable(True)
        self.btn_arm.setToolTip("Record audio when a signal appears (same as Settings > Record audio on signal)")
        self.btn_rec_a = QtWidgets.QPushButton("Rec A")
        self.btn_rec_a.setCheckable(True)
        self.btn_rec_a.setToolTip("Record audio now, until Rec A is clicked again")
        self.btn_rec_a.setStyleSheet("QPushButton:checked { background-color: #b03030; color: white; }")
        self.btn_rec_iq = QtWidgets.QPushButton("Rec IQ")
        self.btn_rec_iq.setCheckable(True)
        self.btn_rec_iq.setToolTip("Record IQ now, until Rec IQ is clicked again (no length limit)")
        self.btn_rec_iq.setStyleSheet("QPushButton:checked { background-color: #b03030; color: white; }")
        controls.addWidget(self.btn_arm)
        controls.addWidget(self.btn_rec_a)
        controls.addWidget(self.btn_rec_iq)
        controls.addWidget(self.btn_save)
        controls.addWidget(self.mode_btn)
        controls.addWidget(self.btn_marks)
        controls.addWidget(self.btn_calls)
        # Settings menu: display options, and the FFT size (applied in place)
        self.settings_menu = QtWidgets.QMenu(self)
        self.act_raw = self.settings_menu.addAction("Raw power")
        self.act_raw.setCheckable(True)
        self.act_raw.setChecked(True)
        self.act_avg = self.settings_menu.addAction("Time average")
        self.act_avg.setCheckable(True)
        self.act_avg.setChecked(False)
        self.an.set_avg(False)          # startup default: no time average
        self.act_avg.toggled.connect(self.an.set_avg)
        self.act_iqc = self.settings_menu.addAction("IQ image correction")
        self.act_iqc.setCheckable(True)
        has_iqc = hasattr(self.radio, "set_iq_correct")      # RTL-SDR only
        self.act_iqc.setEnabled(has_iqc)
        if has_iqc:
            self.act_iqc.setChecked(self.radio.iq_correct)
            self.act_iqc.toggled.connect(self._set_iq_correct)
        self.act_dsq = self.settings_menu.addAction("Direct sampling uses the Q input (off: I input)")
        self.act_dsq.setCheckable(True)
        has_dsq = getattr(self.radio, "has_direct_input", False)     # RTL-SDR only
        self.act_dsq.setEnabled(has_dsq)
        if has_dsq:
            self.act_dsq.setChecked(self.radio.direct_input == 2)
            self.act_dsq.toggled.connect(self._set_direct_q)
        self.place_group = QtGui.QActionGroup(self)           # exclusive: one placement at a time
        self.place_actions = {}
        for key, label in (("free", "Tuned frequency: free"),
                           ("centre", "Tuned frequency at centre of display"),
                           ("left", "Tuned frequency at left edge of display")):
            a = self.settings_menu.addAction(label)
            a.setCheckable(True)
            self.place_group.addAction(a)
            a.triggered.connect(lambda _=False, k=key: self._set_tune_place(k))
            self.place_actions[key] = a
        self.place_actions["free"].setChecked(True)
        self.act_fsk_crc = self.settings_menu.addAction("FSK16: show CRC failures")
        self.act_fsk_crc.setCheckable(True)
        self.act_fsk_crc.setChecked(True)
        self.settings_menu.addSeparator()
        self.act_iq = self.settings_menu.addAction("Record IQ on signal")
        self.act_iq.setCheckable(True)
        self.act_iq.toggled.connect(self._set_iq)
        self.act_iq_span = self.settings_menu.addAction("IQ at display span")
        self.act_iq_span.setCheckable(True)
        self.act_iq_span.toggled.connect(self._set_iq_span)
        self.act_iq_timing = self.settings_menu.addAction("Record timing, IQ and audio (pre-roll, post-roll)...")
        self.act_iq_timing.triggered.connect(lambda _=False: self._iq_timing_dialog())
        self.act_aud = self.settings_menu.addAction("Record audio on signal")
        self.act_aud.setCheckable(True)
        self.act_aud.toggled.connect(self._set_audio)
        self.settings_menu.addSeparator()
        self.agc_available = hasattr(self.radio, "set_agc")
        self.act_agc = self.settings_menu.addAction("AGC")
        self.act_agc.setCheckable(True)
        self.act_agc.setEnabled(self.agc_available)
        if self.agc_available:
            self.act_agc.setChecked(bool(self.radio.agc_on))
            self.act_agc.toggled.connect(self._set_agc)
        self.settings_menu.addSeparator()
        self.act_spur_sub = self.settings_menu.addAction(f"Subtract spur map (sets FFT {SPUR_NFFT})")
        self.act_spur_sub.setCheckable(True)
        self.act_spur_sub.setToolTip(f"The spur map only matches FFT size {SPUR_NFFT}: while it is subtracted "
                                     f"the display uses that size. Choosing another FFT size turns subtraction off.")
        self.settings_menu.setToolTipsVisible(True)
        self.act_spur_sub.toggled.connect(self._set_spur_sub)
        self.drift_csv_30 = False       # Drift CSV: one row per 30 s wall-clock mark instead of every second
        self.act_drift_csv30 = self.settings_menu.addAction("Drift CSV: one row per 30 s")
        self.act_drift_csv30.setCheckable(True)
        self.act_drift_csv30.setToolTip("Write the drift_*.csv row from the measurement nearest each :00 and :30 "
                                        "of the clock, instead of every measurement (about once a second)")
        self.act_drift_csv30.toggled.connect(self._set_drift_csv30)
        self.act_spur_make = self.settings_menu.addAction("Make spur map (144-148 MHz)...")
        self.act_spur_make.triggered.connect(lambda _=False: self._make_spur_map())
        self.act_spur_show = self.settings_menu.addAction("Show spur map...")
        self.act_spur_show.triggered.connect(lambda _=False: self._show_spur_map())
        self.act_mon = self.settings_menu.addAction("Monitor 144-148 MHz (log signals)")
        self.act_mon.setCheckable(True)
        self.act_mon.toggled.connect(self._set_monitor)
        self.act_chscan = self.settings_menu.addAction("Channel scan (scan_list.csv)")
        self.act_chscan.setCheckable(True)
        self.act_chscan.toggled.connect(self._set_chscan)
        self.settings_menu.addSeparator()
        self.nfft_menu = self.settings_menu.addMenu("FFT size")
        self.nfft_group = QtGui.QActionGroup(self)
        self.nfft_actions = {}
        for n in NFFT_CHOICES:
            a = self.nfft_menu.addAction(f"{n}   bin {self.rate / n:.2f} Hz")
            a.setCheckable(True)
            a.setChecked(n == self.an.nfft)
            self.nfft_group.addAction(a)
            a.triggered.connect(lambda _=False, n=n: self._on_nfft_action(n))
            self.nfft_actions[n] = a
        self.btn_settings = QtWidgets.QPushButton("Settings  ▾")
        self.btn_settings.setMenu(self.settings_menu)
        controls.addWidget(self.btn_settings)
        # Background: raises the colour floor so most of the background noise is one solid colour
        self.floor_frac = 0.0
        self.floor_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.floor_slider.setRange(0, 95)
        self.floor_slider.setValue(0)
        self.floor_slider.setFixedWidth(110)
        self.floor_slider.setToolTip("Background: raise to make the background noise one solid colour")
        self.floor_slider.valueChanged.connect(self._set_floor)
        controls.addWidget(self.floor_slider)
        controls.addStretch(1)
        self.btn_exit = QtWidgets.QPushButton("Exit")
        controls.addWidget(self.btn_exit)

        self.span_box.currentIndexChanged.connect(self.on_span)
        self.save_menu = QtWidgets.QMenu(self)
        self.save_menu.addAction("Save PNG image").triggered.connect(self.save_png)
        self.save_menu.addAction("Save blue trace as CSV").triggered.connect(self.save_trace_csv)
        self.btn_save.setMenu(self.save_menu)
        self.btn_save.setToolTip("Save PNG image (Ctrl+S) or the blue trace as CSV")
        self.save_shortcut = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+S"), self)
        self.save_shortcut.activated.connect(self.save_png)
        self.btn_popout.clicked.connect(self.pop_out)
        self.btn_exit.clicked.connect(self.exit_app)
        self.btn_marks.toggled.connect(self._set_marks_visible)
        self.btn_calls.toggled.connect(self._set_calls_visible)
        self._sync_guard = False                                   # Arm rec and the menu item are one setting
        self.btn_arm.toggled.connect(self._arm_toggled)
        self.act_aud.toggled.connect(self._aud_toggled)
        self.btn_rec_a.toggled.connect(self._set_rec)
        self.btn_rec_iq.toggled.connect(self._set_rec_iq)
        self.act_raw.toggled.connect(self._on_raw_toggled)
        self.spec.setLabel("left", "Power" if self.act_raw.isChecked() else "SNR", units="dB")
        # small triangle hanging from the top edge of the spectrum, at the tuned frequency
        self.tune_mark = pg.ScatterPlotItem(symbol="t", size=10, pxMode=True,
                                            brush=pg.mkBrush("#ffa000"), pen=None)
        self.tune_mark.setZValue(10)
        self.spec.addItem(self.tune_mark)

        # small red dots near the top of the spectrum: the frequencies where the spur map is subtracted
        self.spur_mark_item = pg.ScatterPlotItem(symbol="o", size=5, pxMode=True,
                                                 brush=pg.mkBrush("#ff2020"), pen=None)
        self.spur_mark_item.setZValue(9)
        self.spec.addItem(self.spur_mark_item)

        # Small titles above the controls, in the top margin. Each is no wider than its control.
        self._titles = []
        for ctl, names in (
            (self.band_box, ("Band",)),
            (self.span_box, ("Span",)),
            (self.blue_box, ("Blue trace", "Trace", "Blue")),
            (self.btn_peak_reset, ("Peak",)),
            (self.btn_pause, ("Display", "View")),
            (self.btn_arm, ("Auto rec", "Arm")),
            (self.btn_rec_a, ("Manual A", "Manual")),
            (self.btn_rec_iq, ("Manual IQ", "Manual")),
            (self.btn_save, ("Save",)),
            (self.mode_btn, ("Mode",)),
            (self.floor_slider, ("Background",)),
        ):
            label = QtWidgets.QLabel(self)
            font = label.font()
            if font.pointSizeF() > 0:
                font.setPointSizeF(max(6.5, font.pointSizeF() - 1.0))
            label.setFont(font)
            label.setStyleSheet("color: #606060;")
            label.setContentsMargins(0, 0, 0, 0)
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignBottom)
            ctl.installEventFilter(self)
            self._titles.append((label, ctl, names))

        # --- one status line: radio/FFT info, transient messages, version
        self.status = QtWidgets.QLabel()
        self.msg = QtWidgets.QLabel()
        self.version_label = QtWidgets.QLabel(f"v{VERSION}")
        self.version_label.setStyleSheet("color: #808080;")
        status_row = QtWidgets.QHBoxLayout()
        self.rate_label = QtWidgets.QLabel()
        self.utc_label = QtWidgets.QLabel("UTC --:--:--")
        self.utc_label.setStyleSheet("font-family: monospace; font-weight: bold;")
        status_row.addWidget(self.utc_label)
        status_row.addWidget(self.status)
        self.tx_label = QtWidgets.QLabel()
        status_row.addWidget(self.rate_label)
        status_row.addWidget(self.tx_label)
        status_row.addWidget(self.msg, 1)
        status_row.addWidget(self.version_label)

        # --- audio out: a row under the controls, starting just right of the frequency entry
        self.speaker = None                 # Speaker while audio out is on
        self.spk_stream = None              # sounddevice output stream while audio out is on
        self._spk_tune = None               # tuning the speaker last started from
        self._spk_stat_t = 0.0              # when the level readout was last refreshed
        self.btn_audio = QtWidgets.QToolButton()
        self.btn_audio.setCheckable(True)
        self.btn_audio.setAutoRaise(False)
        self.btn_audio.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaVolume))
        self.btn_audio.setToolTip("Audio out: play the tuned signal through the chosen output device")
        self.btn_audio.toggled.connect(self._set_audio_out)
        self.audio_mode_box = QtWidgets.QComboBox()
        self.audio_mode_box.addItem("FM", "FM")
        self.audio_mode_box.addItem("AM", "AM")
        self.audio_mode_box.addItem("USB", "USB")
        self.audio_mode_box.addItem("LSB", "LSB")
        self.audio_mode_box.setToolTip("Demodulation: FM (15 kHz), AM (6 kHz), USB or LSB (300 Hz to 3.3 kHz)")
        self.audio_mode_box.currentIndexChanged.connect(self._on_audio_mode)
        self.audio_dev_box = QtWidgets.QComboBox()
        self.audio_dev_box.setFixedWidth(240)
        self.audio_dev_box.setToolTip("Output device for the audio")
        self._fill_audio_devices()
        self.audio_dev_box.currentIndexChanged.connect(self._on_audio_device)
        self.audio_vol = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.audio_vol.setRange(0, 100)
        self.audio_vol.setValue(100)
        self.audio_vol.setFixedWidth(110)
        self.audio_vol.setToolTip("Audio volume")
        self.audio_vol.valueChanged.connect(self._on_audio_volume)
        self.audio_sq = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.audio_sq.setRange(0, 100)
        self.audio_sq.setValue(0)
        self.audio_sq.setFixedWidth(110)
        self.audio_sq.valueChanged.connect(self._on_audio_squelch)
        self._on_audio_squelch(0)
        sq_label = QtWidgets.QLabel("Squelch")
        sq_label.setStyleSheet("color: #606060;")
        self.audio_vu = QtWidgets.QProgressBar()
        self.audio_vu.setRange(0, 100)
        self.audio_vu.setValue(0)
        self.audio_vu.setTextVisible(False)
        self.audio_vu.setFixedWidth(150)
        self.audio_vu.setFixedHeight(12)
        self.audio_vu.setToolTip("Audio level into the output device: -60 to 0 dBFS, rms, smoothed")
        self.audio_db = QtWidgets.QLabel("off")
        self.audio_db.setStyleSheet("color: #606060;")
        self.audio_db.setFixedWidth(64)
        audio_row = QtWidgets.QHBoxLayout()
        audio_row.setContentsMargins(0, 0, 0, 0)
        audio_row.setSpacing(6)
        audio_row.addWidget(self.btn_audio)
        audio_row.addWidget(self.audio_mode_box)
        audio_row.addWidget(self.audio_dev_box)
        audio_row.addWidget(self.audio_vu)
        audio_row.addWidget(self.audio_db)
        audio_row.addWidget(self.audio_vol)
        audio_row.addSpacing(12)
        audio_row.addWidget(sq_label)
        audio_row.addWidget(self.audio_sq)
        self.audio_stat = QtWidgets.QLabel("")
        self.audio_stat.setStyleSheet("color: #606060;")
        audio_row.addSpacing(12)
        audio_row.addWidget(self.audio_stat)
        audio_row.addStretch(1)

        for pw in (self.spec, self.wf_plot):
            pw.getAxis("left").setWidth(60)             # fixed left-axis width
        self.spec.disableAutoRange(axis="y")            # stop y-autoranging from changing labels
        self.wf_plot.disableAutoRange(axis="x")

        spec_row = QtWidgets.QHBoxLayout()
        spec_row.setContentsMargins(0, 0, 0, 0)
        spec_row.setSpacing(0)
        spec_row.addWidget(self.spec, 1)
        spec_row.addWidget(self.count_spacer)
        wf_row = QtWidgets.QHBoxLayout()
        wf_row.setContentsMargins(0, 0, 0, 0)
        wf_row.setSpacing(0)
        wf_row.addWidget(self.wf_plot, 1)
        wf_row.addWidget(self.count_plot)
        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        # the frequency entry sits at the left; the button row and the audio row stack to its right,
        # so the two rows together are no taller than the frequency entry
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.freq_entry)
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(4)
        right.insertSpacing(0, 5)           # headers, buttons and second line move down 5 px
        right.addLayout(controls)
        right.addLayout(audio_row)
        top.addLayout(right, 1)
        lay.addLayout(top)
        lay.addLayout(spec_row, 1)
        lay.addLayout(wf_row, 2)
        lay.addLayout(status_row)
        self.setCentralWidget(central)
        self.resize(1200 + COUNT_STRIP_W, 900)     # widened so the waterfall keeps its width
        self._set_count_strip(self.mode is not None)

        # --- decodes: docked along the bottom, or popped out into its own window
        self.decode_pane = DecodeWindow()
        self.decode_dock = QtWidgets.QDockWidget("FT8 decodes", self)
        self.decode_dock.setObjectName("decodes_dock")
        self.decode_dock.setWidget(self.decode_pane)
        self.decode_pane.top_bar.layout().addWidget(self.btn_popout)
        self.btn_clear_log = QtWidgets.QPushButton("Clear log")     # clears the decodes window in every mode
        self.btn_clear_log.clicked.connect(self._clear_log)
        self.decode_pane.top_bar.layout().addWidget(self.btn_clear_log)
        self.chk_noise = QtWidgets.QCheckBox("Noise stats")
        self.chk_noise.setChecked(True)
        self.chk_noise.setVisible(False)
        self.decode_pane.top_bar.layout().addWidget(self.chk_noise)
        self.btn_ref_reset = QtWidgets.QPushButton("Ref reset")
        self.btn_ref_reset.setVisible(False)
        self.btn_ref_reset.clicked.connect(self._ref_reset)
        self.decode_pane.top_bar.layout().addWidget(self.btn_ref_reset)
        self.btn_check_noise = QtWidgets.QPushButton("Check Noise")
        self.btn_check_noise.setVisible(False)
        self.btn_check_noise.clicked.connect(self._check_noise)
        self.decode_pane.top_bar.layout().addWidget(self.btn_check_noise)
        self.chk_noise.toggled.connect(self._sync_check_btn)
        self.decode_dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, self.decode_dock)
        self.resizeDocks([self.decode_dock], [DECODE_PANE_HEIGHT],
                         QtCore.Qt.Orientation.Vertical)

        self.popout = DecodePopout()
        self.popout.btn_dock.clicked.connect(self.dock_back)
        self.popout.closed.connect(self.dock_back)
        self.popped = False             # True while the history lives in the popout window

        self.stats_win = StatsWindow(lambda: (self.stats, self.stats_mode), clear_fn=self._clear_stats,
                                    hours_fn=self._stats_hours)
        self.decode_pane.btn_stats.clicked.connect(self.show_stats)
        self.wwv_win = WwvStatsWindow(capture_fn=self.save_wwv_capture,
                                      onset_log_fn=self.set_onset_log)

        self.spur_sweep = None          # SpurSweep while a spur map is being made
        self.spur_agc_prev = None       # AGC setting to restore after a sweep, or None if the radio has no AGC control
        self.spur_meta = None           # metadata of the current spur map, or None
        self.spur_lines = None          # linear power of the current map's spur points
        self.spur_sub_on = False        # Subtract spur map
        self._load_spur_map_file()

        self._configure(settle=False)
        self._refresh()
        self._sync_nfft_menu()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(30)

        # --- hover popup: sender's callsign while the pointer is inside a decoded signal's box
        # Parented to the main window so the window manager treats it as this window's tooltip,
        # not one belonging to whichever window (such as the Stats window) last had focus.
        self.pop = QtWidgets.QLabel(self, QtCore.Qt.WindowType.ToolTip)
        self.pop.setFont(QtGui.QFont("sans-serif", 11))
        self.pop.setMargin(6)
        self.pop_mark = None
        self.pop_html = None
        self.pop_hide = QtCore.QTimer(self)
        self.pop_hide.setSingleShot(True)
        self.pop_hide.setInterval(1000)                 # stays at least 1 s after the pointer leaves
        self.pop_hide.timeout.connect(self._hide_popup)
        self.wf_plot.scene().sigMouseMoved.connect(self._on_hover)
        self.wf_plot.viewport().installEventFilter(self)

        # --- spectrum hover readout: frequency and level of the highest blue-trace point nearby
        self.spec_pop = QtWidgets.QLabel(self, QtCore.Qt.WindowType.ToolTip)
        self.spec_pop.setFont(QtGui.QFont("sans-serif", 11))
        self.spec_pop.setMargin(6)
        self.spec_pop.setStyleSheet("background-color: rgba(0, 0, 0, 220); "
                                    "border: 1px solid #00c8ff; color: #00c8ff;")
        self.spec.scene().sigMouseMoved.connect(self._on_spec_hover)
        self.spec.viewport().installEventFilter(self)
        self.spec_pick_hz = None            # frequency a left click on the readout tunes to (100 Hz steps)
        self.spec_marker = pg.ScatterPlotItem(symbol="o", size=12, pen=pg.mkPen("w", width=2),
                                              brush=pg.mkBrush(0, 0, 0, 0))
        self.spec_marker.setVisible(False)
        self.spec.addItem(self.spec_marker)

    # ---- exit: close every window, then leave app.exec() so main() releases the radio
    def _detach_filters(self):
        self.timer.stop()
        self.spec.viewport().removeEventFilter(self)
        self.wf_plot.viewport().removeEventFilter(self)
        for _lbl, ctl, _names in getattr(self, "_titles", ()):
            ctl.removeEventFilter(self)

    def closeEvent(self, ev):
        if self.monitor is not None:
            self._stop_monitor("monitor stopped: program closed")
        if self.chscan is not None:
            self._stop_chscan("channel scan stopped: program closed")
        self.save_settings()
        if self.iq is not None:
            self._iq_log(self.iq.close())
        if self.aud is not None:
            self._iq_log(self.aud.close())
        if self.fsk is not None:
            self._iq_log(self.fsk.close())
        self._stop_speaker()
        self._detach_filters()
        super().closeEvent(ev)

    # ---- audio out: AM or FM demodulation of the tuned IQ to a sound device
    def _fill_audio_devices(self):
        self.audio_dev_box.clear()
        self.audio_dev_box.addItem("System default", None)
        try:
            import sounddevice as sd
            for i, dev in enumerate(sd.query_devices()):
                if dev["max_output_channels"] > 0:
                    self.audio_dev_box.addItem(dev["name"], i)
        except Exception:
            pass                        # no PortAudio: only the default device is offered; start reports errors

    def _set_audio_out(self, on):
        if not on:
            self._stop_speaker()
            return
        if self.rate % SPK_RATE:
            self.msg.setText(f"Audio out needs a receiver rate that is a multiple of {SPK_RATE // 1000} kS/s")
            self.btn_audio.setChecked(False)
            return
        try:
            import sounddevice as sd
            self._stop_speaker()
            self.speaker = Speaker(self.ring, self.rate, self.audio_mode_box.currentData())
            self.speaker.volume = self.audio_vol.value() / 100.0
            self._on_audio_squelch(self.audio_sq.value())
            self._spk_tune = self.tune_hz
            self.spk_stream = sd.OutputStream(samplerate=SPK_RATE, channels=1, dtype="float32",
                                              device=self.audio_dev_box.currentData(),
                                              callback=self._spk_callback)
            self.spk_stream.start()
        except Exception as exc:
            self._stop_speaker()
            self.msg.setText(f"Audio out failed: {exc}")
            self.btn_audio.setChecked(False)

    def _spk_callback(self, outdata, frames, _time, _status):
        spk = self.speaker
        outdata[:, 0] = spk.pull(frames) if spk is not None else 0.0

    def _stop_speaker(self):
        stream, self.spk_stream = self.spk_stream, None
        if stream is not None:
            stream.stop()               # the callback has finished before stop() returns
            stream.close()
        self.speaker = None
        self.audio_stat.setText("")
        self.audio_vu.setValue(0)
        self.audio_db.setText("off")

    def _on_audio_mode(self, _i):
        if self.speaker is not None:
            self.speaker.set_mode(self.audio_mode_box.currentData())

    def _on_audio_device(self, _i):
        if self.btn_audio.isChecked():
            self._set_audio_out(True)   # reopen on the new device

    def _on_audio_squelch(self, v):
        thr = None if v == 0 else -110.0 + 0.6 * v      # 0 is off; 1 to 100 maps to -110 to -50 dBFS
        self.audio_sq.setToolTip("Squelch: off" if thr is None else f"Squelch: audio opens above {thr:.0f} dBFS")
        if self.speaker is not None:
            self.speaker.squelch_db = thr

    def _on_audio_volume(self, v):
        if self.speaker is not None:
            self.speaker.volume = v / 100.0

    # ---- settings file: written on exit, read on start (load_settings and main)
    def settings_dict(self):
        if self.cw_on:
            mode = self.cw_kind
        elif self.wwv_on:
            mode = "WWV"
        elif self.track_on:
            mode = "Track"
        elif self.drift is not None:
            mode = "Drift"
        elif self.fsk is not None:
            mode = "FSK16"
        else:
            mode = self.mode or "Off"
        return {
            "frequency_mhz": round(self._dial_hz() / 1e6, 6),
            "center_mhz": round((self.tune_hz + self.disp_off) / 1e6, 6),
            "span_khz": round(self.span_hz / 1e3, 6),
            "band": self.band_box.currentText(),
            "mode": mode,
            "wwv_mhz": self.wwv_mhz,
            "peak_avg": self.blue_box.currentData(),
            "raw_power": self.act_raw.isChecked(),
            "time_average": self.act_avg.isChecked(),
            "background_percent": self.floor_slider.value(),
            "fsk_show_crc_failures": self.act_fsk_crc.isChecked(),
            "audio_mode": self.audio_mode_box.currentData(),
            "audio_volume": self.audio_vol.value(),
            "audio_squelch": self.audio_sq.value(),
            "tune_place": self.tune_place,
            "iq_span": self.act_iq_span.isChecked(),
            "direct_q": self.act_dsq.isChecked() if self.act_dsq.isEnabled() else None,
            "iq_pre_s": self.iq_pre_s,
            "iq_post_s": self.iq_post_s,
            "fft_size": getattr(self, "fft_user", self.an.nfft),    # the user's choice, not the spur map's
            "spur_subtract": self.spur_sub_on,
            "drift_follow": self.follow_on,
            "drift_csv_30s": self.drift_csv_30,
        }

    def save_settings(self):
        path = os.path.join(os.getcwd(), SETTINGS_NAME)
        try:
            with open(path, "w") as f:
                json.dump(self.settings_dict(), f, indent=2)
        except Exception as e:
            print(f"warning: cannot save {path} ({e})", file=sys.stderr)

    def apply_settings(self, saved, decode_allowed):
        """Restore the mode, peak/average and display settings. The saved window is kept: entering
        a mode does not move the tuning."""
        def get(key, typ):
            v = saved.get(key)
            return v if isinstance(v, typ) else None
        self.manual_tuned = True
        place = get("tune_place", str)
        if place is None and get("center_tune", bool):      # saved by 0.52.0
            place = "centre"
        if place in self.place_actions:                     # before any mode is entered, so every window follows it
            self.place_actions[place].setChecked(True)
            self._set_tune_place(place)
        mode = get("mode", str)
        if mode in ("FT8", "FT4") and not decode_allowed:
            mode = "Off"
        wwv = get("wwv_mhz", (int, float))
        if mode == "WWV" and wwv is not None:
            self._enter_wwv(float(wwv))
        elif mode in ("CW", "FM", "FSK16", "Track", "Drift", "FT8", "FT4", "Off"):
            self._on_mode_action(mode)
        spur = get("spur_subtract", bool)
        if spur is not None and spur != self.spur_sub_on and (not spur or self.spur_meta is not None):
            self.act_spur_sub.setChecked(spur)              # off: the saved FFT size applies again
        csv30 = get("drift_csv_30s", bool)
        if csv30 is not None:
            self.act_drift_csv30.setChecked(csv30)
        follow = get("drift_follow", bool)
        if follow is not None:
            self._set_follow(follow)
        peak = get("peak_avg", str)
        if peak is not None and self.blue_box.findData(peak) >= 0:
            self.blue_box.setCurrentIndex(self.blue_box.findData(peak))
        raw = get("raw_power", bool)
        if raw is not None:
            self.act_raw.setChecked(raw)
        avg = get("time_average", bool)
        if avg is not None:
            self.act_avg.setChecked(avg)
        background = get("background_percent", (int, float))
        if background is not None:
            self.floor_slider.setValue(max(0, min(95, round(background))))
        crc_show = get("fsk_show_crc_failures", bool)
        if crc_show is not None:
            self.act_fsk_crc.setChecked(crc_show)
        amode = get("audio_mode", str)
        if amode is not None and self.audio_mode_box.findData(amode) >= 0:
            self.audio_mode_box.setCurrentIndex(self.audio_mode_box.findData(amode))
        avol = get("audio_volume", (int, float))
        if avol is not None:
            self.audio_vol.setValue(max(0, min(100, round(avol))))
        asq = get("audio_squelch", (int, float))
        if asq is not None:
            self.audio_sq.setValue(max(0, min(100, round(asq))))
        ispan = get("iq_span", (bool,))
        if ispan is not None:
            self.act_iq_span.setChecked(bool(ispan))
        dq = get("direct_q", (bool,))
        if dq is not None and self.act_dsq.isEnabled():
            self.act_dsq.setChecked(dq)
        ipre, ipost = get("iq_pre_s", (int, float)), get("iq_post_s", (int, float))
        if ipre is not None:
            self.iq_pre_s = max(0.0, min(30.0, float(ipre)))
        if ipost is not None:
            self.iq_post_s = max(0.0, min(600.0, float(ipost)))
        # Entering CW, FM or WWV sets its own narrow window, so the saved window is put back last
        center, span = get("center_mhz", (int, float)), get("span_khz", (int, float))
        if center is not None and span is not None and span > 0:
            c_khz, half = float(center) * 1e3, float(span) / 2
            self._tune_window(self.tune_hz / 1e6, c_khz - half, c_khz + half)

    def exit_app(self):
        self._detach_filters()
        self.popout.close()             # re-docks the pane if it was popped out; harmless otherwise
        self.stats_win.close()
        self.wwv_win.close()
        if self.drift_win is not None:
            self.drift_win.close()
        if self.drift_file is not None:
            self.drift_file.close()
        self.close()
        QtWidgets.QApplication.quit()

    # ---- decodes pane: pop out / dock back
    def _bar_controls(self):
        """Buttons of the decodes top bar other than Pop out, in display order."""
        pane = self.decode_pane
        return [pane.btn_stats, pane.btn_split, self.btn_clear_log,
                self.chk_noise, self.btn_ref_reset, self.btn_check_noise]

    def pop_out(self):
        if not self.popped:
            self.popout.lay.addWidget(self.decode_pane)        # moves the whole decodes window
            # the top bar is hidden below, so every button in it moves to the popout's bar
            for i, w in enumerate(self._bar_controls()):
                self.popout.top.insertWidget(1 + i, w)         # after the stretch, before Dock
            self.decode_pane.top_bar.hide()
            self.popped = True
            self.decode_dock.hide()
        self.popout.show()
        self.popout.raise_()
        self.popout.activateWindow()

    def dock_back(self):
        if not self.popped:
            return
        self.decode_dock.setWidget(self.decode_pane)                 # moves the decodes window back
        # restore the bar: Stats, Two panes, Pop out (it never left the bar), then the rest
        bar = self.decode_pane.top_bar.layout()
        bar.insertWidget(1, self.decode_pane.btn_stats)
        bar.insertWidget(2, self.decode_pane.btn_split)
        for i, w in enumerate(self._bar_controls()[2:]):
            bar.insertWidget(4 + i, w)
        self.decode_pane.top_bar.show()
        self.popped = False
        self.popout.hide()
        self.decode_dock.show()
        self.decode_dock.raise_()

    # ---- span selection helpers
    def _select_span(self, khz):
        """Select the matching preset, or add a custom entry, without firing signals."""
        self.span_box.blockSignals(True)
        idx = None
        for i in range(self.span_box.count()):
            data = self.span_box.itemData(i)
            if data is not None and abs(data - khz) < 1e-6:
                idx = i
                break
        if idx is None:
            self.span_box.addItem(f"Custom {khz:g} kHz", khz)
            idx = self.span_box.count() - 1
        self.span_box.setCurrentIndex(idx)
        self.span_box.blockSignals(False)

    # ---- configuration
    def _fft_for_span(self):
        """FFT size for the displayed span: the user's choice, raised below 3 kHz so the bins are finer than the
        span allows at the chosen size. Capped at 65536 points, which keeps the spectrum updating."""
        if self._spur_applied():
            return SPUR_NFFT                # the spur map's FFT size, so its bins match the display
        if self.span_hz >= 3000.0:
            return self.fft_user
        need = self.rate * 100.0 / max(self.span_hz, 1.0)
        size = 1
        while size < need and size < 65536:
            size *= 2
        return max(self.fft_user, min(size, 65536))

    def _configure(self, settle):
        if not hasattr(self, "fft_user"):
            self.fft_user = self.an.nfft    # the FFT size the user chose, before any narrow-span change
        want = self._fft_for_span()
        if want != self.an.nfft:
            self.an.set_nfft(want)
            self.row_s = self.an.row_s
            self.cfg_version += 1
        if self.tune_place == "centre":
            self.disp_off = self.dial_off       # every window change passes through here, so the placement is kept
        elif self.tune_place == "left":
            self.disp_off = self.dial_off + round(self.span_hz / 2)     # the window starts at the dial
        self._flush_tracks()            # a new frequency axis ends any transmission in progress
        self.spec_y = None              # refit the spectrum axis to the new span
        half = self.rate / 2
        lo = max(self.disp_off - self.span_hz / 2, -half)
        hi = min(self.disp_off + self.span_hz / 2, half)
        self.an.configure(self.tune_hz, lo, hi, settle_s=SETTLE_S if settle else 0.0)
        self.f0 = float(self.an.freq_khz[0])
        self.f1 = float(self.an.freq_khz[-1])
        self.spec_y = None
        if self.cw is not None:
            self.cw.set_window(self.tune_hz, lo, hi)
        self._iq_window()

    def _update_tune_mark(self):
        (x0, x1), (y0, y1) = self.spec.viewRange()
        self.tune_mark.setData([self._dial_hz() / 1e3], [y1 - 0.03 * (y1 - y0)])

    def _set_tune_place(self, place):
        self.tune_place = place
        self.cfg_version += 1
        self._configure(settle=False)
        self._refresh()
        self.msg.setText("")

    def _dial_hz(self):
        """The dial: the hardware tuning, plus any software offset added by Drift > Follow."""
        return self.tune_hz + self.dial_off

    def _refresh_axes(self):
        """Axes, dial and status line for the current window, without touching the waterfall buffer."""
        dial = self._dial_hz()
        self.off_axis.tune_hz = float(dial)             # audio offset is measured from the dial
        self.off_axis.picture = None
        self.off_axis.update()
        self.spec.setXRange(self.f0, self.f1, padding=0)
        self.wf_plot.setXRange(self.f0, self.f1, padding=0)
        self.freq_entry.set_hz(int(round(dial)))
        self.setWindowTitle(f"drec1  {self.radio.name}  {dial / 1e6:.6f} MHz")
        clipped = self.span_hz > FT8_AUDIO_MAX_SPAN
        self.status.setText(
            f"{self.rate / 1e3:.0f} kS/s   FFT {self.an.nfft} "
            f"(bin {self.rate / self.an.nfft:.2f} Hz, row {self.row_s * 1e3:.1f} ms)   "
            f"{'LOW-IF' if self.low_if else 'zero-IF'}   "
            f"Decode {self.f0:.3f}-{self.f1:.3f} kHz"
            + (" (3.8 kHz max)" if clipped else ""))

    def _refresh(self):
        self._refresh_axes()
        if self.rows:
            self._realloc(self.rows)
        if self.wwv_on:
            if self.wwv is None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                mlog = os.path.join(os.getcwd(), f"wwv_minutes_{stamp}.csv")
                self.wwv = WwvMonitor(self.ring, self.rate, self.tune_hz, minute_log_path=mlog)
                if self.onset_log_on:
                    self.wwv.start_onset_log(self._onset_log_path())
            elif self.wwv.nominal_hz != self.tune_hz:
                self.wwv.set_nominal(self.tune_hz)      # any retune re-references the carrier
        self._sync_band()
        self._sync_wwv_box()

    # ---- display mode: power above background (SNR) or absolute power
    def _on_raw_toggled(self, on):
        self.an.raw = on
        self.spec.setLabel("left", "Power" if on else "SNR", units="dB")
        self.spec.setYRange(-10 if on else -5, 40, padding=0)   # fixed scale in both modes
        self.spec_y = None
        self.an.peak_db = None
        self.levels = None if on else self.fixed_levels    # colour range is re-set for the new units
        if self.rows:
            self._realloc(self.rows)                        # history is in the other units: clear it

    # ---- decode mode: FT8, FT4, WWV or off (one at a time)
    def _on_mode_action(self, name):
        if name == "FSK16":
            if self._enter_fsk16():
                self._select_mode_box("FSK16")
            return
        if name == "Track":
            self._enter_track()
            self._select_mode_box("Track")
            return
        if name == "Drift":
            self._enter_drift()
            self._select_mode_box("Drift")
            return
        if self.track_on:
            self._leave_track()
        if self.drift is not None:
            self._leave_drift()
        if self.wwv_on:
            self._leave_wwv()
        if self.fsk is not None:
            self._leave_fsk()
        if name in ("CW", "FM"):
            self._enter_cw(name)
            return
        mode = None if name == "Off" else name
        if self.cw_on:
            self._leave_cw()
        if mode is not None and self.an.skip_tx:
            self.blue_box.setCurrentIndex(self.blue_box.findData("peak"))
        if mode != self.mode:
            self._set_mode(mode)
            if mode is not None and not self.manual_tuned:
                self._shift_to(mode)
        self._select_mode_box(name)

    def _select_mode_box(self, name):
        """Show a mode (FT8, FT4, WWV or Off) in the mode menu without firing its handler."""
        for n, a in self.mode_actions.items():
            a.setChecked(n == name)
        for mhz, a in self.wwv_actions:
            a.setChecked(name == "WWV" and abs(mhz - self.wwv_mhz) < 1e-6)
        label = f"WWV {self.wwv_mhz:g} MHz" if name == "WWV" else name
        self.mode_btn.setText(label + "  \u25BE")

    def _menu_save_capture(self):
        try:
            paths = self.save_wwv_capture()
            self.tx_label.setText("Saved " + "  ".join(os.path.basename(p) for p in paths))
        except Exception as e:
            self.tx_label.setText(f"Capture failed: {e}")

    def _set_mode(self, mode):
        self.mode = mode
        self._clear_slot_counts()
        self._set_count_strip(mode is not None)
        self._stats_clock(False)
        if mode is not None and mode != self.stats_mode:    # Stats cover one mode at a time
            self.stats = {}
            self.stats_mode = mode
            self.stats_secs = 0.0
            self.stats_win.mark_dirty()
        self._stats_clock(mode is not None and not self.paused)
        self.cfg_version += 1           # a slot in progress under the old mode is skipped
        self.cur_slot = None            # slot boundaries follow the new cycle length
        self.decode_times.clear()
        self.decode_t0 = time.time() if mode is not None else None
        title = f"{mode} decodes" if mode else "Decodes"
        self.decode_dock.setWindowTitle(title)
        self.popout.setWindowTitle(title)
        self._update_rate()

    def _shift_to(self, mode):
        """Move the tuning and display window to the normal calling frequency for this mode."""
        m = MODES[mode]
        self._tune_window(m["dial_mhz"], m["lo"], m["hi"])

    def _tune_window(self, dial_mhz, lo_khz, hi_khz):
        """Retune to dial_mhz and show lo_khz-hi_khz (absolute kHz). Returns False if the radio refuses."""
        if self._scanning():
            self.msg.setText("A scan is running: turn it off in Settings to tune by hand")
            return False
        tune = round(dial_mhz * 1e6)
        if not self.radio.set_freq(tune):
            self.msg.setText("Tuning failed")
            return False
        self.tune_hz = tune
        self.dial_off = 0.0
        self.levels = self.fixed_levels     # new band: re-learn the colour range from its first rows
        self.disp_off = round((lo_khz + hi_khz) / 2 * 1e3) - tune
        self.span_hz = (hi_khz - lo_khz) * 1e3
        self.cfg_version += 1
        self._select_span(self.span_hz / 1e3)
        self._configure(settle=True)
        self._refresh()
        self.msg.setText("")
        return True

    # ---- band menu
    def on_band(self, _idx):
        dials = self.band_box.currentData()
        if dials is None:
            return
        # FT4 selected: use the FT4 segment of the band; FT8 or off: the FT8 segment
        dial = dials[1] if self.mode == "FT4" else dials[0]
        if dial is None:
            self.msg.setText("No standard FT4 frequency on this band")
            return
        self.manual_tuned = True
        name = self.band_box.currentText()
        if name in BAND_SPAN_OVERRIDE_KHZ:
            half = BAND_SPAN_OVERRIDE_KHZ[name] / 2
            self._tune_window(dial, dial * 1e3 - half, dial * 1e3 + half)
        else:
            self._tune_window(dial, dial * 1e3, dial * 1e3 + BAND_SPAN_KHZ)

    def _sync_band(self):
        """Show the band the tuning lies in, or no band (blank box) if none does."""
        f = self.tune_hz / 1e6
        idx = -1
        for i in range(1, self.band_box.count()):
            lo, hi = BAND_EDGES_MHZ.get(self.band_box.itemText(i), (0.0, 0.0))
            on_dial = any(d is not None and abs(d - f) < 1e-6 for d in self.band_box.itemData(i))
            if on_dial or lo <= f <= hi:
                idx = i
                break
        self.band_box.blockSignals(True)
        self.band_box.setCurrentIndex(idx)
        self.band_box.blockSignals(False)

    # ---- decode rate

    def _update_rate(self):
        """Refresh the decodes-per-hour readout over the last 15 minutes, or since decoding started."""
        name = self.mode or "Decode"
        if self.decode_t0 is None:
            self.rate_label.setText(f"   {name}: off")
            return
        now = time.time()
        start = max(now - RATE_WINDOW_S, self.decode_t0)
        while self.decode_times and self.decode_times[0] < start:
            self.decode_times.popleft()
        span = now - start
        if span < RATE_MIN_SPAN_S:
            self.rate_label.setText(f"   {name} rate: --")
            return
        n = len(self.decode_times)
        basis = (f"last {RATE_WINDOW_S // 60} min" if span >= RATE_WINDOW_S
                 else f"{span / 60:.1f} min so far")
        self.rate_label.setText(f"   {name} rate: {n * 3600 / span:.0f}/h ({basis})")

    def tune_to(self, hz):
        self.retune(hz - self._dial_hz())

    def _on_blue_mode(self, _idx):
        self.blue_mode = self.blue_box.currentData()
        self.an.skip_tx = self.blue_mode == "txskip"
        legend = self.spec.plotItem.legend
        if self.blue_mode == "off":
            # hidden, and out of the legend; the hover readout snaps to the yellow trace instead
            self.spec_avg_curve.setVisible(False)
            if legend.getLabel(self.spec_avg_curve) is not None:
                legend.removeItem(self.spec_avg_curve)
            self.spec_y = None
        else:
            self.spec_avg_curve.setVisible(True)
            if legend.getLabel(self.spec_avg_curve) is None:
                legend.addItem(self.spec_avg_curve, self.blue_box.currentText())
            else:
                legend.getLabel(self.spec_avg_curve).setText(self.blue_box.currentText())
        if self.an.skip_tx:
            self._enter_tx_mode()
        else:
            self._leave_tx_mode()

    def _enter_tx_mode(self):
        self.an.tx.reset_events()
        if self.fsk is not None:
            self._leave_fsk()
        if self.track_on:
            self._leave_track()
        if self.drift is not None:
            self._leave_drift()
        if self.wwv_on:
            self._leave_wwv()
        if self.cw_on:
            self._leave_cw()
        self._set_mode(None)                    # Tx Test, WWV and FT8/FT4 are mutually exclusive
        self._select_mode_box("Off")
        self.decode_dock.setWindowTitle("Tx log")
        self.chk_noise.setVisible(True)
        self.btn_ref_reset.setVisible(True)
        self.btn_check_noise.setVisible(True)
        self._sync_check_btn(self.chk_noise.isChecked())
        self.noise_blk = int(time.time() // NOISE_REPORT_S)
        self.tx_label.setText("Tx Test: listening")

    def _leave_tx_mode(self):
        self.tx_label.setText("")
        self.chk_noise.setVisible(False)
        self.btn_ref_reset.setVisible(False)
        self.btn_check_noise.setVisible(False)
        self.decode_dock.setWindowTitle("Decodes")

    # ---- Track mode: one decodes-pane line and one CSV row per transmission
    def _enter_track(self):
        if self.track_on:
            return
        if self.drift is not None:
            self._leave_drift()
        if self.fsk is not None:
            self._leave_fsk()
        if self.cw_on:
            self._leave_cw()
        if self.wwv_on:
            self._leave_wwv()
        if self.an.skip_tx:
            self.blue_box.setCurrentIndex(self.blue_box.findData("peak"))
        self._set_mode(None)
        self.track_on = True
        self.trk = TrackDetector()
        self.trk_n = 0
        self.trk_path = os.path.join(os.getcwd(), datetime.now().strftime("track_%Y%m%d_%H%M%S.csv"))
        self.trk_file, self.trk_writer = None, None
        try:
            self.trk_file = open(self.trk_path, "w", newline="")
            self.trk_writer = csv.writer(self.trk_file)
            self.trk_writer.writerow(TRACK_CSV_FIELDS)
        except OSError as e:
            self.msg.setText(f"Track CSV not written: {e}")
        self.decode_dock.setWindowTitle("Track log")
        self.popout.setWindowTitle("Track log")
        self._select_mode_box("Track")
        self.rate_label.setText("")
        self.tx_label.setText("Track: listening")

    def _leave_track(self):
        self._flush_tracks()
        self.track_on = False
        self.trk = None
        if self.trk_file is not None:
            self.trk_file.close()
        self.trk_file, self.trk_writer = None, None
        self.tx_label.setText("")
        self.decode_dock.setWindowTitle("Decodes")
        self.popout.setWindowTitle("Decodes")
        self._update_rate()

    # ---- Drift mode: frequency and drift rate of one dominant carrier
    def _enter_drift(self):
        if self.drift is not None:
            self._show_drift_window()
            return
        if self.track_on:
            self._leave_track()
        if self.fsk is not None:
            self._leave_fsk()
        if self.cw_on:
            self._leave_cw()
        if self.wwv_on:
            self._leave_wwv()
        if self.an.skip_tx:
            self.blue_box.setCurrentIndex(self.blue_box.findData("peak"))
        self._set_mode(None)
        self.drift = DriftTracker(self.ring, self.rate)
        self.drift_min = None
        self.drift_lvl.clear()
        self.drift_mark = None
        self.drift_prev_row = None
        path = os.path.join(os.getcwd(), datetime.now().strftime("drift_%Y%m%d_%H%M%S.csv"))
        self.drift_file, self.drift_writer = None, None
        try:
            self.drift_file = open(path, "w", newline="")
            self.drift_writer = csv.writer(self.drift_file)
            self.drift_writer.writerow(DRIFT_CSV_FIELDS)
        except OSError as e:
            self.msg.setText(f"Drift CSV not written: {e}")
        self.decode_dock.setWindowTitle("Drift log")
        self.popout.setWindowTitle("Drift log")
        self._select_mode_box("Drift")
        self.rate_label.setText("")
        self.tx_label.setText(f"Drift: waiting for a peak {DRIFT_MARGIN_DB:.0f} dB above the rest")
        self._show_drift_window()

    def _leave_drift(self):
        self.drift = None
        if self.dial_off != 0.0:
            # other modes take the hardware tuning as the dial: retune the radio to where Follow left the dial
            self.retune(0)
        if self.drift_file is not None:
            self.drift_file.close()
        self.drift_file, self.drift_writer = None, None
        self.tx_label.setText("")
        self.decode_dock.setWindowTitle("Decodes")
        self.popout.setWindowTitle("Decodes")
        self._update_rate()

    def _show_drift_window(self):
        if self.drift_win is None:
            self.drift_win = DriftWindow(clear_fn=self._clear_drift, follow_fn=self._set_follow)
            self.drift_win.set_follow(self.follow_on)
        self.drift_win.show()
        self.drift_win.raise_()

    def _follow(self, f_hz):
        """Drift > Follow: if the carrier is not in the centre display column, move the window, dial and
        audio in whole columns so it is (one column per measurement while drifting). The waterfall's old rows
        and the averaged traces (15 s average, peak hold, background) stay in their columns, so the carrier
        stays centred in all of them. The radio is retuned only
        when the window would come near the edge of the receiver's bandwidth."""
        x = self.an.freq_khz
        if x is None or len(x) < 3:
            return
        col_hz = (float(x[1]) - float(x[0])) * 1e3
        k = int(round((f_hz - float(x[0]) * 1e3) / col_hz)) - len(x) // 2
        if k == 0:
            return
        step = k * col_hz
        half = self.span_hz / 2
        if abs(self.disp_off + step) + half > FOLLOW_EDGE * self.rate / 2 or not self.an.shift_cols(k, carry=False):
            # last resort: retune the radio to the dial, which restarts the display
            self.retune(step)
            self.msg.setText("Follow: radio retuned (window reached the edge of the receiver's bandwidth)")
            return
        self.disp_off += step
        self.dial_off += step
        self.f0 = float(self.an.freq_khz[0])
        self.f1 = float(self.an.freq_khz[-1])
        self._refresh_axes()
        self.dirty = True               # the image is re-placed at the new f0..f1 with its rows unchanged

    def _set_drift_csv30(self, on):
        self.drift_csv_30 = bool(on)
        self.drift_mark = None
        self.drift_prev_row = None

    def _drift_csv_row(self, t, row):
        """Write a measurement's CSV row: every one, or with 'one row per 30 s' only the one nearest each
        :00 and :30 mark (within DRIFT_CSV_TOL_S; a mark with no measurement that close is skipped)."""
        if not self.drift_csv_30:
            self.drift_writer.writerow(row)
            return
        if self.drift_mark is None:
            self.drift_mark = math.ceil(t / DRIFT_CSV_STEP_S) * DRIFT_CSV_STEP_S
        if t < self.drift_mark:
            self.drift_prev_row = (t, row)
            return
        best = (t, row)
        prev = self.drift_prev_row
        if prev is not None and self.drift_mark - prev[0] < t - self.drift_mark:
            best = prev
        if abs(best[0] - self.drift_mark) <= DRIFT_CSV_TOL_S:
            self.drift_writer.writerow(best[1])
        self.drift_mark = (math.floor(t / DRIFT_CSV_STEP_S) + 1) * DRIFT_CSV_STEP_S
        self.drift_prev_row = (t, row)

    def _set_follow(self, on):
        """Drift > Follow on or off. The same setting is shown in the Mode menu, the decodes bar and the
        Drift window; both are kept in step."""
        self.follow_on = bool(on)
        self.act_follow.blockSignals(True)
        self.act_follow.setChecked(self.follow_on)
        self.act_follow.blockSignals(False)
        if self.drift_win is not None:
            self.drift_win.set_follow(self.follow_on)
        if self.drift is not None:
            self.msg.setText("Drift: following the carrier" if self.follow_on
                             else "Drift: not following; the window stays where it is")

    def _clear_drift(self):
        if self.drift is not None:
            self.drift.clear()
        self.drift_lvl.clear()

    def _drift_tick(self):
        """Once per display tick: check the 15 s average for a dominant peak, measure, log and show."""
        dr = self.drift
        peak = dominant_peak(self.an.freq_khz, self.an.ema_long)
        new = dr.process(self.tune_hz, peak)
        snr = carrier_snr_db(self.an.ema_long) if new else None
        for t, _f, c_db in new:
            self.drift_lvl.append((t, 10.0 ** (c_db / 10.0), None if snr is None else 10.0 ** (snr / 10.0)))
        while self.drift_lvl and self.drift_lvl[0][0] < time.time() - DRIFT_LINE_S:
            self.drift_lvl.popleft()
        if new and self.follow_on and dr.state == "tracking":
            self._follow(new[-1][1])
        if new and self.drift_writer is not None:
            fit = dr.rate_fit()
            rate = "" if fit is None else f"{fit[0]:.4f}"
            margin = "" if dr.margin_db is None else f"{dr.margin_db:.1f}"
            snr_txt = "" if snr is None else f"{snr:.1f}"
            for t, f, c_db in new:
                utc = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t)) + f"{t % 1.0:.3f}"[1:]
                self._drift_csv_row(t, [utc, f"{t:.3f}", f"{f:.4f}", rate, margin, f"{c_db:.2f}", snr_txt])
            self.drift_file.flush()
        now = time.time()
        if not new and now - self.drift_shown < 0.5:
            return
        self.drift_shown = now
        fit = dr.rate_fit(now)
        if dr.state != "tracking":
            m = "--" if dr.margin_db is None else f"{dr.margin_db:.1f}"
            text = f"Drift: waiting for a peak {DRIFT_MARGIN_DB:.0f} dB above the rest (now {m} dB)"
        elif fit is None:
            f_now = f"{dr.points[-1][1] / 1e6:.6f} MHz" if dr.points else "--"
            text = f"Drift: {f_now}   rate: collecting ({dr.margin_db:.1f} dB margin)"
        else:
            rate, f_end, rms, n, span = fit
            text = (f"Drift: {f_end / 1e6:.6f} MHz   {rate:+.3f} Hz/min   "
                    f"(last {span:.0f} s, {n} pts, rms {rms * 1e3:.1f} mHz, margin {dr.margin_db:.1f} dB)")
        self.tx_label.setText(text)
        if self.drift_win is not None:
            self.drift_win.set_readout(text[len("Drift: "):])
            self.drift_win.update_from(dr.points, fit)
        minute = int(now // 60)
        if fit is not None and dr.state == "tracking" and minute != self.drift_min:
            self.drift_min = minute
            rate, f_end, rms, n, span = fit
            pw = [v[1] for v in self.drift_lvl]
            sn = [v[2] for v in self.drift_lvl if v[2] is not None]
            c_txt = f"{10.0 * math.log10(sum(pw) / len(pw)):6.1f} dBFS" if pw else "    -- dBFS"
            s_txt = f"SNR {10.0 * math.log10(sum(sn) / len(sn)):5.1f} dB" if sn else "SNR   -- dB"
            line = (f"{time.strftime('%H:%M:%S', time.gmtime(now))}  {f_end / 1e6:.6f} MHz  "
                    f"{rate:+.3f} Hz/min  rms {rms * 1e3:.1f} mHz  {n} pts / {span:.0f} s  "
                    f"carrier {c_txt}  {s_txt}")
            self.decode_pane.append(line, False)

    def _flush_tracks(self):
        if self.trk is not None:
            self._log_tracks(self.trk.flush())

    def _log_tracks(self, recs):
        for r in recs:
            self.decode_pane.append(track_line(r, self.an.raw), False)
            if self.trk_writer is not None:
                self.trk_writer.writerow(track_csv_row(r, self.an.raw))
            self.trk_n += 1
        if recs and self.trk_file is not None:
            self.trk_file.flush()

    def _update_wf_clock(self):
        """Waterfall label: UTC date and minute of the newest row, the same reference as the seconds
        axis. Only changes when rows arrive, so it stays fixed while the display is paused."""
        minute = int(self.newest_wall // 60)
        if minute != self.clock_min:
            self.clock_min = minute
            self.utc_min_lbl.setText(time.strftime("%Y-%m-%d\n%H:%M UTC", time.gmtime(minute * 60)))
            self.utc_min_lbl.adjustSize()

    def _feed_track(self, rows_db):
        """Feed the newest display rows to the track detector. Row times are wall-clock: the newest
        row is the centre of the newest FFT frame, and each earlier row is one row earlier."""
        k = rows_db.shape[0]
        newest = self.newest_wall
        closed = []
        for i in range(k):
            closed.extend(self.trk.feed(rows_db[i], self.an.freq_khz,
                                        newest - (k - 1 - i) * self.row_s))
        self._log_tracks(closed)
        self.tx_label.setText(f"Track: {self.trk_n} logged, {len(self.trk.active)} in progress")

    # ---- FSK16 mode: FSK16-128 frames in the FM audio of a 20 kHz channel. The opening sweep is searched
    # for continuously, and each frame is decoded when it is found, not in time slots.
    def _enter_fsk16(self):
        if self.rate % AUD_RATE:
            self.msg.setText(f"FSK16 needs a receiver rate that is a multiple of {AUD_RATE} S/s")
            return False
        if self.track_on:
            self._leave_track()
        if self.drift is not None:
            self._leave_drift()
        if self.wwv_on:
            self._leave_wwv()
        if self.cw_on:
            self._leave_cw()
        if self.an.skip_tx:
            self.blue_box.setCurrentIndex(self.blue_box.findData("peak"))
        self._set_mode(None)
        self.fsk = FskMonitor(self.ring, self.rate)
        self.decode_dock.setWindowTitle("FSK16 decodes")
        self.popout.setWindowTitle("FSK16 decodes")
        khz = self.tune_hz / 1e3
        self._tune_window(self.tune_hz / 1e6, khz - FSK_SPAN_KHZ / 2, khz + FSK_SPAN_KHZ / 2)
        self.rate_label.setText("")
        self.tx_label.setText("FSK16: listening")
        return True

    def _leave_fsk(self):
        if self.fsk is not None:
            self._iq_log(self.fsk.close())
        self.fsk = None
        self.tx_label.setText("")
        self.decode_dock.setWindowTitle("Decodes")
        self.popout.setWindowTitle("Decodes")
        self._update_rate()

    def _on_fsk(self, rec):
        """Every CRC-passing frame is shown, with each copy. CRC failures are shown if the Settings option is on.
        Only CRC-passing frames go to FSK16.TXT."""
        line = fsk_line(rec)
        if rec.get("crc_ok") or self.act_fsk_crc.isChecked():
            self.decode_pane.append(line, False)
        if not rec.get("crc_ok"):
            return
        self.tx_label.setText(f"FSK16 {rec['mhz']:.4f} MHz: {rec.get('text') or rec.get('call', '')}")
        try:
            with open(self.fsk_txt, "a") as f:
                f.write(line + "\n")
        except OSError as e:
            self.tx_label.setText(f"FSK16.TXT write failed: {e}")

    # ---- CW and FM modes: Morse decoder on a 3 kHz window. CW reads on/off keying of the carrier;
    # FM reads keying of a 400 Hz FM tone from the sidebands of the carrier.
    def _enter_cw(self, kind="CW"):
        if self.fsk is not None:
            self._leave_fsk()
        if self.track_on:
            self._leave_track()
        if self.drift is not None:
            self._leave_drift()
        if self.an.skip_tx:
            self.blue_box.setCurrentIndex(self.blue_box.findData("peak"))
        self._set_mode(None)
        self.cw_on = True
        self.cw_kind = kind
        if kind == "FM":
            if self.fm_plot is None:
                self.fm_plot = FmLevelPlot()
            self.fm_plot.show()
        self.cw = (FmDecoder if kind == "FM" else CwDecoder)(self.ring, self.rate)
        self.decode_dock.setWindowTitle(f"{kind} decodes")
        self.popout.setWindowTitle(f"{kind} decodes")
        self._select_mode_box(kind)
        khz = self.tune_hz / 1e3
        self._tune_window(self.tune_hz / 1e6, khz - CW_SPAN_KHZ / 2, khz + CW_SPAN_KHZ / 2)
        self.cw.set_window(self.tune_hz, self.disp_off - self.span_hz / 2,
                           self.disp_off + self.span_hz / 2)
        self.rate_label.setText("")
        self.tx_label.setText(f"{kind}: listening")

    def _leave_cw(self):
        self.cw_on = False
        self.cw = None
        if self.fm_plot is not None:
            self.fm_plot.hide()
        self.tx_label.setText("")
        self.decode_dock.setWindowTitle("Decodes")
        self.popout.setWindowTitle("Decodes")
        self._update_rate()

    def _on_cw(self, rec):
        kind = rec.get("kind")
        if kind == "char":                           # FM: a character complete while the transmission goes on
            if self.cw_kind == "FM" and self.fm_plot is not None:
                self.fm_plot.add_char(rec)
            return
        if kind == "drop":                           # the transmission was rejected: remove its characters
            if self.fm_plot is not None:
                self.fm_plot.remove_tx(rec["tx"])
            return
        if self.cw_kind == "FM":
            lines, path, tag = fm_lines(rec), self.fm_txt, "FM"
        else:
            lines, path, tag = [cw_line(rec)], self.cw_txt, "CW"
        for line in lines:
            self.decode_pane.append(line, False)
        if self.cw_kind == "FM" and self.fm_plot is not None:
            self.fm_plot.add_decode(rec, self.cw.rate)
        self.tx_label.setText(f"{tag} {rec['mhz']:.4f} MHz: {rec['text']}")
        try:
            with open(path, "a") as f:
                for line in lines:
                    f.write(line + "\n")
        except OSError as e:
            self.tx_label.setText(f"{tag}.TXT write failed: {e}")

    # ---- WWV timing mode: tuned to a WWV frequency with decoding off; separate from Tx Test
    def _enter_wwv(self, mhz):
        if self.fsk is not None:
            self._leave_fsk()
        if self.track_on:
            self._leave_track()
        if self.drift is not None:
            self._leave_drift()
        if self.cw_on:
            self._leave_cw()
        if self.an.skip_tx:
            self.blue_box.setCurrentIndex(self.blue_box.findData("peak"))
        self._set_mode(None)
        self.wwv_mhz = mhz
        self.wwv_on = True
        self.decode_dock.setWindowTitle("WWV timing")
        self.popout.setWindowTitle("WWV timing")
        self._select_mode_box("WWV")
        self._tune_window(mhz, mhz * 1e3 - WWV_SPAN_KHZ / 2, mhz * 1e3 + WWV_SPAN_KHZ / 2)
        self.rate_label.setText("")
        self.tx_label.setText(f"WWV {mhz:.3f} MHz: listening")

    def _leave_wwv(self):
        self.wwv_on = False
        if self.wwv is not None:
            self.wwv.close()
        self.wwv = None
        self.tx_label.setText("")
        self.decode_dock.setWindowTitle("Decodes")
        self.popout.setWindowTitle("Decodes")

    def _sync_wwv_box(self):
        """Tick the WWV submenu entry for the tuned frequency while WWV timing is on."""
        f = self.tune_hz / 1e6
        for mhz, a in self.wwv_actions:
            a.setChecked(self.wwv_on and abs(mhz - f) < 1e-6)

    def _on_wwv_minute(self, rec):
        mhz = self.tune_hz / 1e6
        self.decode_pane.append(wwv_line(rec, mhz), False)
        self.wwv_win.add(rec, mhz)
        car = rec["carrier"]
        cs = "" if car is None else f", carrier {car['hz']:+.2f} Hz, SNR {car['snr']:+.1f} dB"
        self.tx_label.setText(f"WWV {mhz:.3f} MHz: clock {wwv_ms(rec['clock_ms'])}{cs}")

    def _onset_log_path(self):
        return os.path.join(os.getcwd(), datetime.now().strftime("wwv_onsets_%Y%m%d_%H%M%S.csv"))

    def set_onset_log(self, on):
        self.onset_log_on = bool(on)
        if self.wwv is not None:
            if self.onset_log_on:
                self.wwv.start_onset_log(self._onset_log_path())
            else:
                self.wwv.stop_onset_log()

    def save_wwv_capture(self):
        mon = self.wwv
        events = list(mon.recent) if mon is not None else []
        clock = self.wwv_win.recent[-1] if self.wwv_win.recent else None
        return write_wwv_capture(self.ring, self.rate, self.tune_hz, events=events, clock_ms=clock)

    def show_wwv_stats(self):
        self.wwv_win.show()
        self.wwv_win.raise_()
        self.wwv_win.activateWindow()

    def _log_tx(self, r):
        self.decode_pane.append(tx_line(r, self.an.raw), False)

    def _log_noise(self, rep):
        self.decode_pane.append(tx_noise_line(rep), False)

    def _sync_check_btn(self, on):
        self.btn_check_noise.setEnabled(bool(on))

    def _ref_reset(self):
        self.an.tx.reset_reference()
        stamp = time.strftime("%H:%M:%S", time.gmtime())
        self.decode_pane.append(f"{stamp} UTC  reference reset, re-measuring background", False)

    def _check_noise(self):
        rep = self.an.tx.take_noise_report(reset=False)
        if rep is None:
            self.decode_pane.append("noise check: reference not ready yet", False)
            return
        self._log_noise(rep)

    def _clear_log(self):
        """Clear button: empties the lines shown in the decodes window (the CW, Track, Tx or FT8 log).
        Files on disk (ALL.TXT, CW.TXT, track CSV) are not touched."""
        for view in (self.decode_pane.view, self.decode_pane.view_cq, self.decode_pane.view_other):
            view.clear()

    def _clear_stats(self):
        """Clear button on the FT8 stats window: start the per-callsign totals and the hours again."""
        self.stats = {}
        self.stats_secs = 0.0
        if self.stats_run_t0 is not None:
            self.stats_run_t0 = time.time()

    def _stats_hours(self):
        """Hours spent in the stats mode (FT8 or FT4) this run, not counting time in other modes or paused."""
        secs = self.stats_secs
        if self.stats_run_t0 is not None:
            secs += time.time() - self.stats_run_t0
        return secs / 3600.0

    def _stats_clock(self, running):
        """Stop or start the stats-mode hours clock."""
        now = time.time()
        if self.stats_run_t0 is not None:
            self.stats_secs += now - self.stats_run_t0
            self.stats_run_t0 = None
        if running:
            self.stats_run_t0 = now

    def _set_direct_q(self, on):
        if not self.radio.set_direct_input(on):
            self.msg.setText("Direct sampling input could not be changed")
            return
        self.msg.setText(f"Direct sampling input: {'Q' if on else 'I'}")

    def _set_iq_correct(self, on):
        self.radio.set_iq_correct(on)
        self.msg.setText(f"IQ image correction {'on' if on else 'off'}")

    def _set_floor(self, value):
        self.floor_frac = value / 100.0
        if self.levels is not None and self.wf is not None:
            self._compose()

    def _place_titles(self):
        """Put each title in the top margin, centred over its control and no wider than the control."""
        for label, ctl, names in getattr(self, "_titles", ()):
            fm = QtGui.QFontMetrics(label.font())
            w = ctl.width()
            text = next((t for t in names if fm.horizontalAdvance(t) <= w), None)
            if text is None:
                text = fm.elidedText(names[-1], QtCore.Qt.TextElideMode.ElideRight, w)
            origin = ctl.mapTo(self, QtCore.QPoint(0, 0))
            label.setText(text)
            label.setGeometry(origin.x(), origin.y() - fm.height() - 1, w, fm.height())
            label.raise_()
            label.show()

    def showEvent(self, event):
        super().showEvent(event)
        self._place_titles()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_titles()

    # ---- IQ recording: armed from Settings; watches the displayed span, wherever the receiver is tuned
    def _new_iq(self):
        return IqRecorder(self.ring, self.rate, os.getcwd(), threaded=True,
                          pre_s=self.iq_pre_s, post_s=self.iq_post_s)

    def _new_aud(self):
        return AudioRecorder(self.ring, self.rate, os.getcwd(), pre_s=self.iq_pre_s, post_s=self.iq_post_s)

    def _iq_timing_dialog(self):
        """Settings > Record IQ timing: pre-roll before the signal starts, and how long recording continues after it drops."""
        pre, ok = QtWidgets.QInputDialog.getDouble(
            self, "Record timing", "Pre-roll: seconds recorded before the signal starts",
            self.iq_pre_s, 0.0, 30.0, 2)
        if not ok:
            return
        post, ok = QtWidgets.QInputDialog.getDouble(
            self, "Record timing", "Post-roll: seconds recorded after the signal drops to background",
            self.iq_post_s, 0.0, 600.0, 2)
        if not ok:
            return
        self.iq_pre_s, self.iq_post_s = pre, post
        if self.iq is not None and not self.iq.manual:      # an armed recorder takes the new timing now
            self._iq_log(self.iq.close())
            self.iq = self._new_iq()
            self._iq_window()
        if self.aud is not None and not self.aud.manual:    # the audio recorder takes the new timing now
            self._iq_log(self.aud.close())
            self.aud = self._new_aud()
            self._iq_window()
        self.msg.setText(f"Record timing: {pre:.2f} s pre-roll, {post:.2f} s post-roll"
                         + ("  (Rec IQ keeps its current timing until it stops)" if self.iq is not None and self.iq.manual else ""))
    def _set_iq(self, on):
        if on:
            if self.iq is None:                  # an open Rec IQ recording is kept
                self.iq = self._new_iq()
                self._iq_window()
            self.msg.setText("IQ recorder armed: waiting for a signal above the background")
        elif self.iq is not None and self.iq.manual:
            self.msg.setText("IQ recorder disarmed; Rec IQ keeps recording")
        else:
            lines = self.iq.close() if self.iq is not None else []
            self.iq = None
            self._iq_log(lines)
            self.msg.setText("IQ recorder off")

    def _ensure_audio(self):
        """Make sure the audio recorder exists. Returns an error message, or None."""
        if self.aud is not None:
            return None
        ratio = self.rate / AUD_RATE
        if abs(ratio - round(ratio)) > 1e-9:
            return f"audio recording needs a receiver rate that is a multiple of {AUD_RATE // 1000} kHz"
        self.aud = self._new_aud()
        self._iq_window()
        return None

    def _close_audio(self, text):
        lines = self.aud.close() if self.aud is not None else []
        self.aud = None
        self._iq_log(lines)
        self.msg.setText(text)

    def _arm_toggled(self, _on):
        """Arm rec button -> Settings item. Reads the current state, not the signal's argument, and does
        not re-enter itself: a refused start must not set the two controls back and forth."""
        if self._sync_guard:
            return
        self._sync_guard = True
        try:
            self.act_aud.setChecked(self.btn_arm.isChecked())
        finally:
            self._sync_guard = False

    def _aud_toggled(self, _on):
        """Settings item -> Arm rec button (see _arm_toggled)."""
        if self._sync_guard:
            return
        self._sync_guard = True
        try:
            self.btn_arm.setChecked(self.act_aud.isChecked())
        finally:
            self._sync_guard = False

    def _set_audio(self, on):
        if on:
            err = self._ensure_audio()
            if err:
                self.act_aud.setChecked(False)           # the toggle handler runs again with off, then this message stays
                self.btn_arm.setChecked(False)           # the sync above is skipped while the guard is set
                self.msg.setText(err)
                return
            self.msg.setText("audio recorder armed: waiting for a signal above the background")
        elif self.aud is not None and self.aud.manual:
            self.msg.setText("audio recorder disarmed; Rec A keeps recording")
        else:
            self._close_audio("audio recorder off")

    def _set_rec(self, on):
        """Rec A button: record audio now, until clicked again. Shares the audio recorder with Arm rec."""
        if on:
            err = self._ensure_audio()
            if err:
                self.btn_rec_a.setChecked(False)
                self.msg.setText(err)
                return
            self._iq_log(self.aud.set_manual(True))
            self.msg.setText("recording audio until Rec is clicked again")
        elif self.aud is not None:
            self._iq_log(self.aud.set_manual(False))
            if self.act_aud.isChecked():
                self.msg.setText("Rec off: audio recorder still armed")
            else:
                self._close_audio("Rec off")

    def _set_rec_iq(self, on):
        """Rec IQ button: record IQ now, until clicked again. Shares the IQ recorder with Settings > Record IQ on signal."""
        if on:
            if self.iq is None:
                self.iq = self._new_iq()
                self._iq_window()
            self._iq_log(self.iq.set_manual(True))
            self.msg.setText("recording IQ until Rec IQ is clicked again")
        elif self.iq is not None:
            self._iq_log(self.iq.set_manual(False))
            if self.act_iq.isChecked():
                self.msg.setText("Rec IQ off: IQ recorder still armed")
            else:
                self._iq_log(self.iq.close())
                self.iq = None
                self.msg.setText("Rec IQ off")

    def _iq_span_on(self):
        return getattr(self, "act_iq_span", None) is not None and self.act_iq_span.isChecked()

    def _set_iq_span(self, on):
        """Settings > IQ at display span: IQ files are resampled to the displayed span. Open recordings are
        closed and reopened at the new setting."""
        self._iq_window()
        self.msg.setText("IQ recordings at display span" if on else "IQ recordings at full receiver rate")

    def _iq_window(self):
        """Pass the tuning and displayed span to the recorders. A change restarts them."""
        half = self.span_hz / 2
        if self.iq is not None:
            self._iq_log(self.iq.retarget(self.tune_hz, self.disp_off - half, self.disp_off + half,
                                          self._iq_span_on()))
        if self.aud is not None:
            self._iq_log(self.aud.retarget(self.tune_hz, self.disp_off - half, self.disp_off + half))
        if self.fsk is not None:
            self._iq_log(self.fsk.retarget(self.tune_hz, self.disp_off - half, self.disp_off + half))

    def _iq_log(self, lines):
        for line in lines:
            self.decode_pane.append(line, False)
            self.msg.setText(line)

    # ---- Settings: FFT size, applied in place
    def _on_nfft_action(self, n):
        """The waterfall and the background average start again. Frequency, span, band and mode are kept."""
        self.fft_user = n
        if self._spur_applied() and n != SPUR_NFFT:
            # the spur map only fits its own FFT size: the new size wins and subtraction goes off
            self.spur_sub_on = False
            self._set_spur_checked(False)
            self._push_spur()
            self.msg.setText(f"FFT {n}: spur map subtraction turned off (the map needs FFT {SPUR_NFFT})")
        if n == self.an.nfft:
            return
        self.an.set_nfft(n)
        self.row_s = self.an.row_s
        self.cfg_version += 1          # decodes still in flight were built on the old rows
        self._configure(settle=False)  # rebuilds the displayed bins, averages and the rate detector
        self._refresh()                # re-sizes the waterfall buffer and updates the status line

    def _update_tx_label(self):
        tx = self.an.tx
        unit = "(raw)" if self.an.raw else "(SNR)"
        if tx.active and tx.center is not None:
            pk = "--" if tx.tx_peak is None else f"{tx.tx_peak:+.1f}"
            text = (f"Tx in progress: {self.an.freq_khz[tx.center] / 1e3:.4f} MHz, "
                    f"peak {pk} dB {unit}")
        elif tx.last is not None:
            text = "Last Tx: " + tx_line(tx.last, self.an.raw)
        else:
            text = "Tx Test: listening"
        self.tx_label.setText(text)

    def _set_paused(self, on):
        self._flush_tracks()            # pausing or resuming ends any transmission in progress
        if self.iq is not None:
            self._iq_log(self.iq.restart("receiver stopped" if on else "receiver restarted"))
        if self.aud is not None:
            self._iq_log(self.aud.restart("receiver stopped" if on else "receiver restarted"))
        self.paused = on
        self._stats_clock(not on and self.mode is not None)     # paused time does not count as hours
        self.btn_pause.setText("Resume" if on else "Pause")
        if on:
            self.radio.stop()
            self.msg.setText("Paused: receiver stopped")
            return
        self.cur_slot = None                    # no decode of the slot that straddles the pause
        self.an.next_pos = None                 # resync the analyzer with the ring
        self.an.tx.reset_events()
        if self.radio.resume():
            self.msg.setText("")
        else:
            self.msg.setText("Receiver restart failed")

    def _reset_peak(self):
        if self.blue_mode == "off":
            return
        if self.blue_mode == "avg":
            # restart the 15 s average from the live trace, shown at once even if paused
            self.an.restart_average()
            if self.an.spec_avg_db is not None:
                self.spec_avg_curve.setData(self.an.freq_khz, self.an.spec_avg_db)
        else:
            self.an.peak_db = None

    def _update_spur_marks(self):
        """Red dots just below the top of the spectrum plot, one at each frequency where the spur map is
        subtracted. Drawn in data coordinates like the tune triangle, at a fixed fraction of the current
        view height below the top edge, so they stay at the top whatever the dB range."""
        try:
            marks = self.an.spur_marks if self._spur_applied() else None
            if marks is None or len(marks) == 0:
                self.spur_mark_item.setData([], [])
                return
            (x0, x1), (y0, y1) = self.spec.viewRange()
            self.spur_mark_item.setData(np.asarray(marks, dtype=float),
                                        np.full(len(marks), y1 - 0.08 * (y1 - y0)))
        except Exception as e:                        # report instead of stopping the display tick
            self.spur_mark_item.setData([], [])
            self.msg.setText(f"Spur marks failed: {e}")

    def _fit_spec_y(self, spec_db, blue):
        """Raw power: fit the spectrum axis to the traces. The floor is 5 dB below the 5th percentile
        of the live trace in the current span; the top sits 5 dB above the highest trace."""
        lo = math.floor(float(np.percentile(spec_db, 5))) - 5
        hi = math.ceil(float(np.max(spec_db)))
        if blue is not None:
            hi = max(hi, math.ceil(float(np.max(blue))))
        hi += 5
        if self.spec_y is None or abs(lo - self.spec_y[0]) > 3 or abs(hi - self.spec_y[1]) > 3:
            self.spec_y = (lo, hi)                      # small changes are ignored: no label jitter
            self.spec.setYRange(lo, hi, padding=0)

    # ---- spur map: sweep 144-148 MHz to record the receiver's own spurs, then subtract them from the display
    def _spur_applied(self):
        return bool(self.spur_sub_on and self.spur_lines is not None)

    def _push_spur(self):
        if self._spur_applied():
            self.an.set_spur(self.spur_lines, self.spur_meta["lo_hz"], self.spur_meta["df_hz"])
        else:
            self.an.set_spur(None, 0.0, 1.0)

    def _set_agc(self, on):
        """Settings > AGC. With AGC off the attenuator setting applies; the averages restart at the new level."""
        self.radio.set_agc(on)
        self._configure(settle=True)
        self.msg.setText(f"AGC {'on' if on else 'off'}")

    def _set_agc_checked(self, on):
        self.act_agc.blockSignals(True)
        self.act_agc.setChecked(on)
        self.act_agc.blockSignals(False)

    def _set_spur_checked(self, on):
        self.act_spur_sub.blockSignals(True)
        self.act_spur_sub.setChecked(on)
        self.act_spur_sub.blockSignals(False)

    def _load_spur_map_file(self):
        """Startup: use spur_map.npz from the working directory when it was made at this sample rate and FFT size."""
        path = os.path.join(os.getcwd(), SPUR_FILE)
        if not os.path.exists(path):
            return
        try:
            lines, meta = load_map(path)
        except Exception as e:
            self.msg.setText(f"Spur map not loaded: {e}")
            return
        if abs(float(meta.get("rate_hz", 0)) - self.rate) > 0.5 or int(meta.get("nfft", 0)) != SPUR_NFFT:
            self.msg.setText(f"Spur map was made at {meta.get('rate_hz')} S/s, FFT {meta.get('nfft')}: subtraction off")
            return
        self.spur_meta = meta
        self.spur_lines = lines
        self.spur_sub_on = True
        self._set_spur_checked(True)
        self._push_spur()
        gain = getattr(self.radio, "gain_label", "unknown")
        if meta.get("gain") != gain:
            self.msg.setText(f"Spur map was made with {meta.get('gain')}, now {gain}: subtracting anyway")

    def _set_spur_sub(self, on):
        if on and self.spur_meta is None:
            self._set_spur_checked(False)
            self.msg.setText("No spur map yet: use Make spur map in Settings")
            return
        self.spur_sub_on = on
        self._push_spur()
        self._configure(settle=False)
        self._refresh()
        self._sync_nfft_menu()
        self.msg.setText(f"Spur map subtracted from the display (FFT {SPUR_NFFT})" if on
                         else f"Spur map not subtracted (FFT {self.fft_user})")

    def _sync_nfft_menu(self):
        """Tick the FFT size in force: the spur map's while it is subtracted, otherwise the user's choice."""
        n = SPUR_NFFT if self._spur_applied() else getattr(self, "fft_user", self.an.nfft)
        a = self.nfft_actions.get(n)
        if a is not None:
            a.setChecked(True)

    def _spur_tune(self, hz):
        return bool(self.radio.can_tune(hz) and self.radio.set_freq(hz))

    def _make_spur_map(self):
        if self._scanning():
            self.msg.setText("Turn off the monitor or channel scan before making a spur map")
            return
        if self.spur_sweep is not None:            # the same command cancels a sweep in progress
            self.spur_sweep.cancel()
            self._finish_spur()
            return
        n = len(sweep_centres(self.rate))
        minutes = n * (SPUR_DWELL_S + SPUR_SETTLE_S) / 60.0
        text = ("Connect a 50 ohm load in place of the antenna, then press OK.\n\n"
                f"The receiver will step across 144-148 MHz in {n} windows, about {minutes:.1f} minutes. "
                "The live display pauses meanwhile; the same menu item cancels. "
                "AGC is switched off for the sweep and restored afterwards.")
        ok = QtWidgets.QMessageBox.question(self, "Make spur map", text,
                                            QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel)
        if ok != QtWidgets.QMessageBox.Ok:
            return
        self.spur_agc_prev = None
        if self.agc_available:                      # a map at changing gain is meaningless
            self.spur_agc_prev = self.radio.agc_on
            self.radio.set_agc(False)
            self._set_agc_checked(False)
            self.act_agc.setEnabled(False)
        self.spur_sweep = SpurSweep(self.ring, self.rate, self._spur_tune)
        self.act_spur_make.setText("Cancel spur map")
        if self.spur_sweep.done:                    # the first window could not be tuned
            self._finish_spur()
            return
        self.msg.setText(f"Spur map: window 1 of {n}")

    def _show_spur_map(self):
        """Settings > Show spur map: the map in memory (loaded or just made), whether or not it is subtracted."""
        if self.spur_lines is None or self.spur_meta is None:
            self.msg.setText("No spur map yet: use Make spur map first")
            return
        self.spur_win = SpurMapWindow(self.spur_lines, self.spur_meta, os.path.join(os.getcwd(), SPUR_LOG))
        self.spur_win.show()
        self.spur_win.raise_()

    # ---- monitor: scan 144-148 MHz window by window, log signals that stay above the background, record their audio
    def _set_mon_checked(self, on):
        self.act_mon.blockSignals(True)
        self.act_mon.setChecked(on)
        self.act_mon.blockSignals(False)

    def _monitor_refusal(self):
        if self.spur_lines is None or self.spur_meta is None:
            return "Scanning needs a spur map: use Make spur map first"
        if abs(float(self.spur_meta.get("rate_hz", 0)) - self.rate) > 0.5:
            return "Scanning needs a spur map made at this sample rate: make a new one"
        if self.spur_sweep is not None:
            return "Wait for the spur map sweep to finish"
        if self.mode is not None or self.track_on or self.drift is not None or self.cw_on or self.wwv_on or self.fsk is not None:
            return "Scanning needs decoding off: turn off the decode mode first"
        ratio = self.rate / AUD_RATE
        if abs(ratio - round(ratio)) > 1e-9:
            return f"Scanning needs a receiver rate that is a multiple of {AUD_RATE // 1000} kHz"
        return None

    def _set_monitor(self, on):
        """Settings > Monitor 144-148 MHz."""
        if not on:
            if self.monitor is not None:
                self._stop_monitor("monitor stopped")
            return
        if self.monitor is not None:
            return
        if self.chscan is not None:
            self._set_mon_checked(False)
            self.msg.setText("Turn off the channel scan before starting the monitor")
            return
        err = self._monitor_refusal()
        if err:
            self._set_mon_checked(False)
            self.msg.setText(err)
            return
        self.mon_home = self.tune_hz
        self.mon_aud = AudioRecorder(self.ring, self.rate, os.getcwd()) if MON_AUDIO else None
        self.mon_agc_prev = None
        if self.agc_available:          # the threshold is relative to each window's median: the gain must not change in it
            self.mon_agc_prev = self.radio.agc_on
            self.radio.set_agc(False)
            self._set_agc_checked(False)
            self.act_agc.setEnabled(False)
        self.monitor = Monitor(self.ring, self.rate, self._monitor_tune, self.spur_lines,
                               self.spur_meta["lo_hz"], self.spur_meta["df_hz"],
                               self.mon_aud, self._monitor_log)
        self.monitor.start()
        if self.monitor.state == "idle":    # the first window could not be tuned
            self._stop_monitor("monitor stopped: tuning failed")
            return
        self._mon_txt = ""
        self.msg.setText("Monitor on: scanning 144-148 MHz")

    def _stop_monitor(self, reason, restore=True):
        mon, self.monitor = self.monitor, None
        running = mon is not None and mon.state != "idle"
        if mon is not None:
            mon.stop(reason)
        if self.mon_aud is not None:
            if not running:             # Monitor.stop closes the recorder only when it was running
                self._iq_log(self.mon_aud.close())
            self.mon_aud = None
        if restore:
            if self.mon_agc_prev is not None:
                self.radio.set_agc(self.mon_agc_prev)
            self.mon_agc_prev = None
            if self.agc_available:
                self._set_agc_checked(bool(self.radio.agc_on))
                self.act_agc.setEnabled(True)
            if self.mon_home is not None and self.mon_home != self.tune_hz:
                if not self._monitor_tune(self.mon_home):
                    self.msg.setText("Tuning back to the chosen frequency failed")
        self.mon_home = None
        self._set_mon_checked(False)

    def _monitor_tune(self, hz):
        """Retune for the monitor. The display follows; the window placement and the recorders stay as they are."""
        if not self._spur_tune(hz):
            return False
        self.tune_hz = hz
        self.levels = self.fixed_levels     # a new window: re-learn the colour range from its first rows
        self.cfg_version += 1
        self._configure(settle=True)
        self._refresh()
        return True

    def _monitor_log(self, lines):
        if not lines:
            return
        try:
            with open(os.path.join(os.getcwd(), MON_LOG), "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError as e:
            self.msg.setText(f"Monitor log not written: {e}")
        for line in lines:
            self.decode_pane.append(line, False)
        self.msg.setText(lines[-1])

    def _monitor_status(self):
        text = self.monitor.describe()
        if text != self._mon_txt:
            self._mon_txt = text
            self.msg.setText(text)

    # ---- channel scan: tune to each frequency in scan_list.csv in turn, record up to 4 s of any FM signal found
    def _set_chs_checked(self, on):
        self.act_chscan.blockSignals(True)
        self.act_chscan.setChecked(on)
        self.act_chscan.blockSignals(False)

    def _scanning(self):
        return self.monitor is not None or self.chscan is not None

    def _set_chscan(self, on):
        """Settings > Channel scan (scan_list.csv)."""
        if not on:
            if self.chscan is not None:
                self._stop_chscan("channel scan stopped")
            return
        if self.chscan is not None:
            return
        if self.monitor is not None:
            self._set_chs_checked(False)
            self.msg.setText("Turn off the monitor before starting the channel scan")
            return
        err = self._monitor_refusal()
        if err:
            self._set_chs_checked(False)
            self.msg.setText(err)
            return
        try:
            freqs, notes = read_scan_list(os.path.join(os.getcwd(), CHAN_LIST))
        except (OSError, ValueError) as e:
            self._set_chs_checked(False)
            self.msg.setText(f"Channel scan: cannot read {CHAN_LIST}: {e}")
            return
        chans = []
        for hz in freqs:
            if hz in chans:
                notes.append(f"{hz / 1e6:.4f} MHz is listed twice, kept once")
            elif not self.radio.can_tune(hz):
                notes.append(f"{hz / 1e6:.4f} MHz is outside the receiver's range, skipped")
            else:
                chans.append(hz)
        self._chs_log(notes)
        if not chans:
            self._set_chs_checked(False)
            self.msg.setText(f"Channel scan: no usable frequencies in {CHAN_LIST}")
            return
        self.chs_home = self.tune_hz
        self.chs_aud = AudioRecorder(self.ring, self.rate, os.getcwd())
        self.chs_agc_prev = None
        if self.agc_available:          # a detection is relative to each channel's median: the gain must not change
            self.chs_agc_prev = self.radio.agc_on
            self.radio.set_agc(False)
            self._set_agc_checked(False)
            self.act_agc.setEnabled(False)
        self.chscan = ChannelScan(self.ring, self.rate, self._monitor_tune, self.spur_lines,
                                  self.spur_meta["lo_hz"], self.spur_meta["df_hz"],
                                  self.chs_aud, self._chs_log, chans)
        self.chscan.start()
        if self.chscan.state == "idle":     # the first channel could not be tuned
            self._stop_chscan("channel scan stopped: tuning failed")
            return
        self._chs_txt = ""
        self.msg.setText(f"Channel scan on: {len(chans)} channels from {CHAN_LIST}")

    def _stop_chscan(self, reason):
        sc, self.chscan = self.chscan, None
        if sc is not None:
            sc.stop(reason)
        if self.chs_aud is not None:
            self._iq_log(self.chs_aud.close())
            self.chs_aud = None
        if self.chs_agc_prev is not None:
            self.radio.set_agc(self.chs_agc_prev)
        self.chs_agc_prev = None
        if self.agc_available:
            self._set_agc_checked(bool(self.radio.agc_on))
            self.act_agc.setEnabled(True)
        if self.chs_home is not None and self.chs_home != self.tune_hz:
            if not self._monitor_tune(self.chs_home):
                self.msg.setText("Tuning back to the chosen frequency failed")
        self.chs_home = None
        self._set_chs_checked(False)

    def _chs_log(self, lines):
        if not lines:
            return
        try:
            with open(os.path.join(os.getcwd(), CHAN_LOG), "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError as e:
            self.msg.setText(f"Channel scan log not written: {e}")
        for line in lines:
            self.decode_pane.append(line, False)
        self.msg.setText(lines[-1])

    def _chs_status(self):
        text = self.chscan.describe()
        if text != self._chs_txt:
            self._chs_txt = text
            self.msg.setText(text)

    def _spur_tick(self):
        sw = self.spur_sweep
        sw.process()
        if sw.done:
            self._finish_spur()
        else:
            samp, med = sw.last_stats
            last = "" if sw.i == 0 else f"; last window: samples {samp:.1f} dB, median {med:.1f} dB"
            self.msg.setText(f"Spur map: window {sw.i + 1} of {len(sw.centres)}, "
                             f"{sw.centres[sw.i] / 1e6:.3f} MHz{last}")

    def _finish_spur(self):
        sw = self.spur_sweep
        self.spur_sweep = None
        self.act_spur_make.setText("Make spur map (144-148 MHz)...")
        if self.spur_agc_prev is not None:
            self.radio.set_agc(self.spur_agc_prev)
            self.spur_agc_prev = None
        if self.agc_available:
            self._set_agc_checked(bool(self.radio.agc_on))
            self.act_agc.setEnabled(True)
        if not self.radio.set_freq(self.tune_hz):
            self.msg.setText("Tuning back to the chosen frequency failed")
        npts = None
        if sw.windows_done == 0:
            msg = sw.error or "Spur map cancelled"
        else:
            meta = {
                "rate_hz": self.rate, "nfft": SPUR_NFFT, "df_hz": sw.df,
                "lo_hz": SPUR_BAND_LO_HZ, "hi_hz": SPUR_BAND_HI_HZ,
                "gain": getattr(self.radio, "gain_label", "unknown"),
                "made_utc": datetime.utcnow().isoformat(timespec="seconds"),
                "windows_done": sw.windows_done, "windows_total": len(sw.centres),
                "complete": sw.windows_done == len(sw.centres) and sw.error is None,
            }
            lines = spur_lines(sw.grid, sw.df)
            npts = int(np.count_nonzero(lines))
            try:
                save_map(os.path.join(os.getcwd(), SPUR_FILE), lines, meta)
            except OSError as e:
                msg = f"Spur map not saved: {e}"
            else:
                self.spur_meta = meta
                self.spur_lines = lines
                self.spur_sub_on = True
                self._set_spur_checked(True)
                msg = (f"Spur map saved to {SPUR_FILE}: {sw.windows_done} of {len(sw.centres)} windows, "
                       f"{sw.df:.2f} Hz grid" + ("" if meta["complete"] else " (partial)"))
        self._write_spur_log(sw, npts)
        self._push_spur()
        self._configure(settle=True)
        self._refresh()
        self.msg.setText(f"{msg}; per-window log in {SPUR_LOG}")

    def _write_spur_log(self, sw, npts):
        """Diagnostic log of the sweep, one line per window, written beside spur_map.npz."""
        gain = getattr(self.radio, "gain_label", "unknown")
        head = (f"drec1 {VERSION} spur sweep {datetime.now().isoformat(timespec='seconds')}  "
                f"rate {self.rate} S/s  gain {gain}  windows {sw.windows_done} of {len(sw.centres)}")
        try:
            with open(os.path.join(os.getcwd(), SPUR_LOG), "w") as f:
                f.write(head + "\n")
                for line in sw.log:
                    f.write(line + "\n")
                if sw.error:
                    f.write(f"error: {sw.error}\n")
                if npts is not None:
                    f.write(f"spur points stored: {npts}\n")
        except OSError as e:
            self.msg.setText(f"Spur log not written: {e}")

    # ---- control callbacks
    def retune(self, delta_hz):
        """Move the dial by delta_hz. A software dial offset left by Drift > Follow is folded into the
        hardware tuning here, and the display window keeps its place relative to the dial."""
        if self._scanning():
            self.msg.setText("A scan is running: turn it off in Settings to tune by hand")
            return
        new = int(round(self.tune_hz + self.dial_off + delta_hz))
        if not self.radio.can_tune(new):
            self.msg.setText(f"Out of tuning range ({self.radio.range_label})")
            return
        if not self.radio.set_freq(new):
            self.msg.setText("Tuning failed")
            return
        self.disp_off -= new - self.tune_hz - delta_hz      # the window moves by delta_hz, as the dial does
        self.tune_hz = new
        self.dial_off = 0.0
        self.manual_tuned = True
        self.cfg_version += 1
        self._configure(settle=True)
        self._refresh()
        self.msg.setText("")

    def on_span(self, _idx):
        self.manual_tuned = True
        data = self.span_box.currentData()
        khz = self.rate / 1e3 if data is None else float(data)
        khz = min(khz, self.rate / 1e3)
        self.span_hz = khz * 1e3
        self.cfg_version += 1
        self._configure(settle=False)
        self._refresh()
        self.msg.setText("")

    def save_png(self):
        path = os.path.join(os.getcwd(), datetime.now().strftime("drec1_%Y%m%d_%H%M%S.png"))
        pix = self.grab()
        if self.spec_pop.isVisible():
            # the spectrum readout is a separate top-level window, which grab() leaves out
            p = QtGui.QPainter(pix)
            self.spec_pop.render(p, self.spec_pop.pos() - self.mapToGlobal(QtCore.QPoint(0, 0)))
            p.end()
        if pix.save(path, "PNG"):
            self.msg.setText(f"Saved {path}")
        else:
            self.msg.setText("Save failed")

    def save_trace_csv(self):
        """Save the blue trace as currently displayed (15 s average or peak hold) as a CSV file.
        With the blue trace off, the live (yellow) trace is saved."""
        curve = self.spec_curve if self.blue_mode == "off" else self.spec_avg_curve
        x, y = curve.getData()
        if x is None or y is None or len(x) == 0:
            self.msg.setText("No trace to save yet")
            return
        kind = {"avg": "avg", "off": "live"}.get(self.blue_mode, "peak")
        unit = "power" if self.an.raw else "snr"
        path = os.path.join(os.getcwd(), datetime.now().strftime(f"drec1_{kind}_%Y%m%d_%H%M%S.csv"))
        try:
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frequency_kHz", f"{kind}_{unit}_dB"])
                for xv, yv in zip(x, y):
                    w.writerow([f"{xv:.4f}", f"{yv:.2f}"])
        except OSError as e:
            self.msg.setText(f"CSV save failed: {e}")
            return
        self.msg.setText(f"Saved {path}")

    def _set_marks_visible(self, on):
        self.show_marks = on
        if not on and self.ov is not None:
            self.ov.fill(0)
        self.dirty = True

    def _set_calls_visible(self, on):
        self.show_call = on
        self.dirty = True

    # ---- events: title placement, and the hover popups
    def eventFilter(self, obj, ev):
        try:
            return self._filter_events(obj, ev)
        except RuntimeError:
            return False            # at exit the widgets are already deleted; there is nothing left to update

    def _filter_events(self, obj, ev):
        # A control that changes size or moves (the mode button's text changes its width) moves its title too.
        if ev.type() in (QtCore.QEvent.Type.Resize, QtCore.QEvent.Type.Move) \
                and any(ctl is obj for _lbl, ctl, _names in getattr(self, "_titles", ())):
            self._place_titles()
        if obj is self.wf_plot.viewport():
            if ev.type() == QtCore.QEvent.Type.Leave and self.pop.isVisible():
                self.pop_hide.start()
            elif (ev.type() == QtCore.QEvent.Type.MouseButtonPress
                  and ev.button() == QtCore.Qt.MouseButton.LeftButton
                  and self.pop.isVisible() and self.pop_mark is not None):
                sp = self.wf_plot.mapToScene(ev.position().toPoint())
                p = self.wf_plot.getViewBox().mapSceneToView(sp)
                if self._mark_at(p.x(), p.y()) is self.pop_mark:
                    QtGui.QDesktopServices.openUrl(
                        QtCore.QUrl(f"https://www.qrz.com/db/{self.pop_mark['call']}"))
        if obj is self.spec.viewport():
            if ev.type() == QtCore.QEvent.Type.Leave:
                self._hide_spec_readout()
            elif (ev.type() == QtCore.QEvent.Type.MouseButtonPress
                  and ev.button() == QtCore.Qt.MouseButton.LeftButton
                  and self.spec_pick_hz is not None):
                if self.mode not in ("FT8", "FT4"):     # the FT8 and FT4 dials stay where they are
                    self.tune_to(self.spec_pick_hz)
                self._hide_spec_readout()
        return super().eventFilter(obj, ev)

    def _hide_spec_readout(self):
        self.spec_pick_hz = None
        self.spec_pop.hide()
        self.spec_marker.setVisible(False)

    @staticmethod
    def _peak_khz(x, y, i):
        """Frequency in kHz of the peak at bin i: parabolic interpolation over the neighbouring bins,
        rounded to 1 Hz."""
        if 0 < i < len(x) - 1:
            a, b, c = float(y[i - 1]), float(y[i]), float(y[i + 1])
            den = a - 2.0 * b + c
            if den < 0.0:
                d = min(0.5, max(-0.5, 0.5 * (a - c) / den))
                step = float(x[i + 1] - x[i]) if d > 0 else float(x[i] - x[i - 1])
                return round((float(x[i]) + d * step) * 1e3) / 1e3
        return round(float(x[i]) * 1e3) / 1e3

    def _on_spec_hover(self, scene_pos):
        vb = self.spec.getViewBox()
        curve = self.spec_curve if self.blue_mode == "off" else self.spec_avg_curve   # snap to the visible trace
        x_data, y_data = curve.getData()
        if (x_data is None or len(x_data) == 0 or y_data is None
                or not vb.sceneBoundingRect().contains(scene_pos)):
            self._hide_spec_readout()
            return
        p = vb.mapSceneToView(scene_pos)
        x0, x1 = vb.viewRange()[0]
        khz_per_px = (x1 - x0) / max(vb.width(), 1)
        idx = np.flatnonzero(np.abs(x_data - p.x()) <= SPEC_SNAP_PX * khz_per_px)
        if idx.size == 0:
            self._hide_spec_readout()
            return
        i = idx[int(np.argmax(y_data[idx]))]
        f_khz = self._peak_khz(x_data, y_data, i)
        if self.span_hz < 3000.0:                          # below 3 kHz a click tunes to the exact peak
            self.spec_pick_hz = int(round(f_khz * 1e3))
        else:
            self.spec_pick_hz = int(round(x_data[i] * 1e3 / 100.0)) * 100     # 100 Hz steps
        unit = "(raw)" if self.an.raw else "(SNR)"
        f_mhz = f_khz / 1000.0                             # the report: 1 Hz
        self.spec_pop.setText(f"{f_mhz:.6f} MHz   {y_data[i]:+.1f} dB {unit}")
        self.spec_marker.setData([x_data[i]], [y_data[i]])
        self.spec_marker.setVisible(True)
        self.spec_pop.adjustSize()
        self.spec_pop.move(QtGui.QCursor.pos() + QtCore.QPoint(18, 18))
        self.spec_pop.show()

    def _mark_at(self, x_khz, y_s):
        """Most recent decoded box with a callsign under the given plot coordinates, or None."""
        if self.newest_s is None or not self.rows:
            return None
        j = y_s / self.row_s + self.rows                # fractional buffer row, as in _row_index
        for m in reversed(self.marks):
            if not m.get("call") or not m["x0"] <= x_khz <= m["x0"] + m["w"]:
                continue
            if self._row_index(m["s0"]) <= j < self._row_index(m["s1"]) + 1:
                return m
        return None

    def _on_hover(self, scene_pos):
        vb = self.wf_plot.getViewBox()
        if not vb.sceneBoundingRect().contains(scene_pos):
            return
        p = vb.mapSceneToView(scene_pos)
        m = self._mark_at(p.x(), p.y())
        if m is None:
            if self.pop.isVisible() and not self.pop_hide.isActive():
                self.pop_hide.start()
            return
        self.pop_hide.stop()
        if m is not self.pop_mark:
            self.pop_mark = m
            self.pop_html = None
            colour = "#b7410e" if m["cq"] else "#ffffff"
            self.pop.setStyleSheet(f"background-color: rgba(0, 0, 0, 220); "
                                   f"border: 1px solid {colour}; color: {colour};")
        html = self._popup_html(m)
        if html != self.pop_html:                       # refreshed in case a grid arrived since
            self.pop_html = html
            self.pop.setText(html)
            self.pop.adjustSize()
        self.pop.move(QtGui.QCursor.pos() + QtCore.QPoint(18, 18))
        self.pop.show()

    def _popup_html(self, m):
        grid = self.grids.get(m["call"])
        lines = [f"<div style='font-size:18pt; font-weight:bold'>{m['call']}</div>"]
        if grid:
            miles = grid_distance_miles(MY_GRID, grid)
            lines.append(f"<div>Grid {grid}, {miles:.0f} mi</div>")
        lines.append(f"<div>SNR {m['snr']:+d} dB</div>")
        lines.append(f"<div>Offset {m['offset']} Hz</div>")
        return "".join(lines)

    def _hide_popup(self):
        self.pop.hide()
        self.pop_mark = None
        self.pop_html = None

    def _drop_label(self, m):
        item = m.pop("label", None)
        if item is not None:
            self.wf_plot.removeItem(item)

    def _sync_call_labels(self):
        """Place each sender's callsign in the middle of its signal box; hidden with Mark or Call off.
        Where two labels would overlap, one moves up and the other down by half a label height."""
        show = self.show_marks and self.show_call
        fm = QtGui.QFontMetrics(QtGui.QFont("sans-serif", 8))
        lab_h = fm.height()                                 # rows: the waterfall has one row per pixel
        px_per_khz = self.wf_plot.getViewBox().width() / max(self.f1 - self.f0, 1e-9)
        entries = []
        for m in self.marks:
            if not show or not m.get("call") or self.newest_s is None:
                self._drop_label(m)
                continue
            r0 = self._row_index(m["s0"])
            r1 = self._row_index(m["s1"])
            lo, hi = max(r0, 0), min(r1, self.rows - 1)     # visible part of the box
            if lo > hi:
                self._drop_label(m)
                continue
            item = m.get("label")
            if item is None:
                item = pg.TextItem(m["call"], color=MARK_RGBA_CQ[:3] if m["cq"] else (200, 200, 200),
                                   anchor=(0.5, 0.5), fill=pg.mkBrush(0, 0, 0, 170))
                item.setFont(QtGui.QFont("sans-serif", 8))
                self.wf_plot.addItem(item)
                m["label"] = item
            cx_khz = m["x0"] + m["w"] / 2
            entries.append({"item": item, "cx_khz": cx_khz,
                            "x_px": (cx_khz - self.f0) * px_per_khz,
                            "w_px": fm.horizontalAdvance(m["call"]) + 6,
                            "row": (lo + hi) / 2 + 0.5, "shift": 0.0})
        for i, b in enumerate(entries):
            for a in entries[:i]:
                if a["shift"] or b["shift"]:               # each label moves at most once
                    continue
                if (abs(a["x_px"] - b["x_px"]) < (a["w_px"] + b["w_px"]) / 2
                        and abs(a["row"] - b["row"]) < lab_h):
                    half = lab_h / 2
                    up, down = (a, b) if a["row"] >= b["row"] else (b, a)
                    up["shift"], down["shift"] = half, -half
        for e in entries:
            e["item"].setPos(e["cx_khz"], (e["row"] + e["shift"] - self.rows) * self.row_s)

    # ---- FT8 slot handling
    def _index_at(self, now, boundary):
        return self.ring.total - int((now - boundary) * self.rate)

    def _start_decode(self, slot_time, start_idx, cfg_ver):
        stamp = time.strftime("%H:%M:%S", time.gmtime(slot_time))
        if cfg_ver != self.cfg_version:
            self.msg.setText(f"Slot {stamp} UTC skipped: window changed during slot")
            return
        if self.decoding:
            self.msg.setText(f"Slot {stamp} UTC skipped: previous decode still running")
            return
        z = self.ring.read(start_idx, int(round(MODES[self.mode]["slot_s"] * self.rate)))
        if z is None:
            self.msg.setText(f"Slot {stamp} UTC skipped: samples overwritten")
            return
        self.decoding = True
        cfg = (self.tune_hz, self.disp_off, self.span_hz, self.mode)
        threading.Thread(target=self._decode_thread, args=(z, slot_time, cfg, start_idx),
                         daemon=True).start()

    def _decode_thread(self, z, slot_time, cfg, start_idx):
        tune_hz, disp_off, span_hz, mode = cfg
        try:
            recs = run_decode(z, self.rate, slot_time, tune_hz, disp_off, span_hz,
                              self.jt9_path, self.shm_dir, mode)
            for rec in recs:
                rec["s0"] = start_idx              # sample index of the slot start
            stamp = time.strftime("%H:%M:%S", time.gmtime(slot_time))
            self.bridge.count.emit({"s0": start_idx, "mode": mode, "n": len(recs)})
            self.bridge.status.emit(f"Slot {stamp} UTC: {len(recs)} decodes")
            for rec in recs:
                self.bridge.decode.emit(rec)
        except Exception as e:
            self.bridge.status.emit(f"Decode error: {e}")
        finally:
            self.bridge.done.emit()

    def _on_decode(self, rec):
        is_cq = rec["msg"].startswith("CQ ")
        self.decode_pane.append(rec["line"], is_cq)
        if rec["call"] and rec["grid"]:
            self.grids[rec["call"]] = rec["grid"]          # last grid heard from each call, this session
        self._update_stats(rec, is_cq)
        if self.decode_t0 is not None and rec["mode"] == self.mode:
            self.decode_times.append(rec["slot"])
        try:
            with open(self.all_txt, "a") as f:
                f.write(rec["line"] + "\n")
        except OSError as e:
            self.msg.setText(f"ALL.TXT write failed: {e}")
        self.marks.append({
            "s0": rec["s0"],
            "s1": rec["s0"] + int(round(MODES[rec["mode"]]["slot_s"] * self.rate)),
            "cq": is_cq,
            "call": rec["call"],
            "snr": rec["snr"],
            "offset": rec["offset"],
            "x0": rec["rf_hz"] / 1e3,
            "w": MODES[rec["mode"]]["tone_bw"] / 1e3,
        })
        if self.newest_s is not None and self.rows:      # forget boxes scrolled off, even when hidden
            keep = []
            for old in self.marks:
                if self._row_index(old["s1"]) >= 0:
                    keep.append(old)
                else:
                    self._drop_label(old)
            self.marks = keep
        self.dirty = True

    def _update_stats(self, rec, is_cq):
        """Add one decode to the per-callsign totals shown in the Stats window."""
        call = rec["call"]
        if not call or rec["mode"] != self.stats_mode:   # unidentified sender, or a leftover from the old mode
            return
        snr, slot = rec["snr"], rec["slot"]
        s = self.stats.get(call)
        if s is None:
            s = self.stats[call] = {"first": slot, "last": slot, "total": 0, "cq": 0,
                                    "snr_min": snr, "snr_max": snr, "snr_sum": 0, "grid": None,
                                    "rpt_to": set()}
        s["first"] = min(s["first"], slot)
        s["last"] = max(s["last"], slot)
        s["total"] += 1
        s["cq"] += int(is_cq)
        s["snr_min"] = min(s["snr_min"], snr)
        s["snr_max"] = max(s["snr_max"], snr)
        s["snr_sum"] += snr
        if rec["grid"]:
            s["grid"] = rec["grid"]
        addressee = report_to(rec["msg"])
        if addressee:
            s["rpt_to"].add(addressee)
        self.stats_win.mark_dirty()

    def show_stats(self):
        self.stats_win.rebuild()
        self.stats_win.show()
        self.stats_win.raise_()
        self.stats_win.activateWindow()

    def _on_decode_status(self, text):
        self.msg.setText(text)

    def _on_decode_done(self):
        self.decoding = False
        self._update_rate()     # once per FT8 slot, after that slot's decodes have been counted

    # ---- decode count strip beside the waterfall
    def _set_count_strip(self, on):
        self.count_plot.setVisible(on)
        self.count_spacer.setVisible(on)

    def _clear_slot_counts(self):
        for e in self.slot_counts:
            if e["item"] is not None:
                self.count_plot.removeItem(e["item"])
        self.slot_counts = []

    def _on_slot_count(self, info):
        if info["mode"] != self.mode:           # slot decoded under the previous mode
            return
        span = int(round(MODES[info["mode"]]["slot_s"] * self.rate))
        self.slot_counts.append({"s0": info["s0"], "s1": info["s0"] + span,
                                 "n": info["n"], "item": None})
        self.dirty = True

    def _sync_count_labels(self):
        """Centre each slot's decode count on that slot's rows in the strip."""
        if self.newest_s is None or not self.rows:
            return
        keep = []
        for e in self.slot_counts:
            r0 = self._row_index(e["s0"])
            r1 = self._row_index(e["s1"])
            if r1 < 0:                          # scrolled off the top: forget it
                if e["item"] is not None:
                    self.count_plot.removeItem(e["item"])
                continue
            keep.append(e)
            if e["item"] is None:
                item = pg.TextItem(str(e["n"]), color=(200, 200, 200), anchor=(0.5, 0.5),
                                   fill=pg.mkBrush(0, 0, 0, 170))
                item.setFont(QtGui.QFont("sans-serif", 9))
                self.count_plot.addItem(item)
                e["item"] = item
            lo, hi = max(r0, 0), min(r1, self.rows - 1)
            e["item"].setPos(0.5, ((lo + hi) / 2 + 0.5 - self.rows) * self.row_s)
        self.slot_counts = keep

    # ---- waterfall
    def _realloc(self, h):
        """Make the waterfall exactly h rows, one row per screen pixel."""
        self.rows = h
        ncols = len(self.an.freq_khz)
        self.wf = np.full((h, ncols), -1e9, dtype=np.float32)
        self.ov = np.zeros((h, ncols), dtype=np.uint8)
        self.valid_rows = 0
        self.wf_plot.setYRange(-h * self.row_s, 0, padding=0)
        self.dirty = True

    def _compress(self, x, knee):
        """Linear up to the calibrated top, then logarithmic so strong signals keep their gradient."""
        K = self.compress
        if K <= 0:
            return x
        over = np.maximum(x - knee, 0.0)
        return np.where(x <= knee, x, knee + K * np.log1p(over / K))

    def _row_index(self, s):
        """Buffer row holding the waterfall row that starts at sample s (newest row = bottom)."""
        return self.rows - 1 - int(round((self.newest_s - s) / self.an.hop))

    def _paint_marks(self):
        """Write corner brackets for each decode into the overlay codes, in row/column space."""
        h = self.rows
        freq = self.an.freq_khz
        ncols = len(freq)
        keep = []
        for m in self.marks:
            r0 = self._row_index(m["s0"])
            r1 = self._row_index(m["s1"])
            if r1 < 0:                              # scrolled off the top: forget it
                self._drop_label(m)
                continue
            keep.append(m)
            c0 = int(np.searchsorted(freq, m["x0"], side="left"))
            c1 = int(np.searchsorted(freq, m["x0"] + m["w"], side="right"))
            c1 = max(c1, c0 + 1)
            c0 = min(c0, ncols - 1)
            c1 = min(c1, ncols)
            if c0 >= c1:
                continue
            flag = 2 if m["cq"] else 1
            arm_c = max(2, int(0.4 * (c1 - c0)))   # horizontal arm, columns
            arm_r = max(2, int(0.2 * (r1 - r0 + 1)))   # vertical arm, rows

            # CQ outlines are 2 px: each stroke also paints the pixel just inside it
            t = 1 if m["cq"] else 0
            for k in range(t + 1):
                # vertical arms along the left and right edges, clipped to the buffer
                for col in (c0 + k, c1 - 1 - k):
                    if not 0 <= col < ncols:
                        continue
                    ta, tb = max(r0, 0), min(r0 + arm_r, h)
                    ba, bb = max(r1 - arm_r + 1, 0), min(r1 + 1, h)
                    if ta < tb:
                        self.ov[ta:tb, col] = flag
                    if ba < bb:
                        self.ov[ba:bb, col] = flag
                # horizontal arms at the top and bottom corners
                for row in (r0 + k, r1 - k):
                    if 0 <= row < h:
                        self.ov[row, c0:c0 + arm_c] = flag
                        self.ov[row, c1 - arm_c:c1] = flag
        self.marks = keep

    def _compose(self):
        """Build one RGBA image of waterfall + overlay and hand it to the image item."""
        lo, knee = self.levels
        top = float(self._compress(knee + HEADROOM_DB, knee))
        lo = lo + self.floor_frac * (top - lo)      # the Background control raises the colour floor
        comp = self._compress(self.wf, knee)
        scale = max(top - lo, 1e-9)
        idx = np.clip((comp - lo) / scale * 255.0, 0, 255).astype(np.uint8)
        rgba = self.lut_rgba[idx]                   # (rows, cols, 4) uint8
        if self.show_marks and self.ov is not None:
            rgba[self.ov == 1] = MARK_RGBA_OTHER
            rgba[self.ov == 2] = MARK_RGBA_CQ
        if self.show_marks and self.mode is not None and self.newest_s is not None:
            self._paint_slot_lines(rgba)
        self.img.setImage(np.ascontiguousarray(rgba.transpose(1, 0, 2)), autoLevels=False)
        self.img.setRect(QtCore.QRectF(self.f0, -self.rows * self.row_s,
                                       self.f1 - self.f0, self.rows * self.row_s))

    def _paint_slot_lines(self, rgba):
        """Draw one row across the waterfall at each decode slot boundary (FT8 15 s, FT4 7.5 s)."""
        slot_s = MODES[self.mode]["slot_s"]
        now = time.time()
        b = math.ceil((now - self.rows * self.row_s) / slot_s) * slot_s
        while b <= now:
            r = self._row_index(self._index_at(now, b))
            if 0 <= r < self.rows:
                rgba[r, :] = SLOT_LINE_RGBA
            b += slot_s

    def tick(self):
        sec = int(time.time())
        if sec != self.clock_sec:
            self.clock_sec = sec
            self.utc_label.setText("UTC " + time.strftime("%H:%M:%S", time.gmtime(sec)))
        if self.paused:
            return
        h = int(self.wf_plot.getViewBox().height())
        if h > 10 and h != self.rows:
            self._realloc(h)

        # decode slot boundaries: UTC multiples of the mode's cycle (15 s FT8, 7.5 s FT4)
        now = time.time()
        slot_s = MODES[self.mode]["slot_s"] if self.mode is not None else 15.0
        slot_b = int(now // slot_s) * slot_s
        if self.cur_slot is None:
            self.cur_slot = (slot_b, self._index_at(now, slot_b), self.cfg_version)
        elif slot_b != self.cur_slot[0]:
            prev_b, prev_idx, prev_ver = self.cur_slot
            if self.mode is not None:
                self._start_decode(prev_b, prev_idx, prev_ver)
            self.cur_slot = (slot_b, self._index_at(now, slot_b), self.cfg_version)

        if self.spur_sweep is not None:
            self._spur_tick()
            rows_db, spec_db = None, None
        else:
            rows_db, spec_db = self.an.process()
        if self.monitor is not None:
            if self.mode is not None or self.track_on or self.drift is not None or self.cw_on or self.wwv_on or self.fsk is not None:
                self._stop_monitor("monitor stopped: a decode mode was turned on")
            else:
                self.monitor.process()
                self._monitor_status()
        if self.chscan is not None:
            if self.mode is not None or self.track_on or self.drift is not None or self.cw_on or self.wwv_on or self.fsk is not None:
                self._stop_chscan("channel scan stopped: a decode mode was turned on")
            else:
                self.chscan.process()
                if self.chscan.state == "idle":
                    self._stop_chscan("channel scan finished")
                else:
                    self._chs_status()
        if rows_db is not None:
            self.newest_wall = time.time() - self.an.nfft / (2.0 * self.rate)
            self._update_wf_clock()
        if self.track_on and self.trk is not None and rows_db is not None:
            self._feed_track(rows_db)
        if self.drift is not None:
            self._drift_tick()
        if self.wwv_on and self.wwv is not None:
            for rec in self.wwv.process():
                self._on_wwv_minute(rec)
        self._update_tune_mark()
        if self.speaker is not None:
            db = self.speaker.level_db()
            self.audio_vu.setValue(int(round(min(100.0, max(0.0, (db + 60.0) / 60.0 * 100.0)))))
            self.audio_db.setText("--" if db < -90.0 else f"{db:.0f} dBFS")
            now = time.time()
            if now - self._spk_stat_t >= 1.0:       # level readout, once a second
                self._spk_stat_t = now
                self.audio_stat.setText(self.speaker.status())
            if self.tune_hz != self._spk_tune:      # a retune moves the signal: restart the stream position
                self._spk_tune = self.tune_hz
                self.speaker.reset()
            self.speaker.offset_hz = float(self.dial_off)     # Drift > Follow: audio stays on the dial
            self.speaker.process()
        if self.fsk is not None:
            frames, msgs = self.fsk.process()
            self._iq_log(msgs)
            for rec in frames:
                self._on_fsk(rec)
        if self.cw_on and self.cw is not None:
            for rec in self.cw.process():
                self._on_cw(rec)
            if self.cw_kind == "FM" and self.fm_plot is not None and self.fm_plot.isVisible():
                self.fm_plot.update_from(self.cw, self.ring.total)
        if self.iq is not None:
            self._iq_log(self.iq.take_log())
        if self.aud is not None:
            self._iq_log(self.aud.process())
        if self.an.skip_tx:
            self._update_tx_label()
            blk = int(time.time() // NOISE_REPORT_S)
            if blk != self.noise_blk:
                self.noise_blk = blk
                rep = self.an.tx.take_noise_report()
                if rep is not None and self.chk_noise.isChecked():
                    self._log_noise(rep)
            res = self.an.tx.new_result
            if res is not None:
                self.an.tx.new_result = None
                self._log_tx(res)
        if rows_db is not None and self.wf is not None:
            k = min(rows_db.shape[0], self.rows)
            if k < self.rows:
                self.wf[:-k] = self.wf[k:]
                self.ov[:-k] = self.ov[k:]          # overlay scrolls with the pixels
            self.wf[-k:] = rows_db[-k:]
            self.ov[-k:] = 0
            self.newest_s = self.an.next_pos - self.an.hop
            self.valid_rows = min(self.valid_rows + k, self.rows)

            if self.levels is None and self.valid_rows >= LEVELS_MIN_ROWS:
                v = self.wf[-self.valid_rows:][::2, ::4]     # valid data only
                lo, hi = np.percentile(v, [5, 99.5])
                hi = max(float(hi), float(lo) + 1.0)
                self.levels = (float(lo), hi)                # frozen after this

            self.spec_curve.setData(self.an.freq_khz, spec_db)
            self._update_spur_marks()
            if self.blue_mode == "off":
                blue = None
            elif self.blue_mode in ("peak", "txskip"):
                blue = self.an.peak_db
            else:
                blue = self.an.spec_avg_db
            if blue is not None:
                self.spec_avg_curve.setData(self.an.freq_khz, blue)
            if self.an.raw:
                self._fit_spec_y(spec_db, blue)
            self.dirty = True

        # One image update per change: waterfall pixels and marks together
        if self.dirty and self.wf is not None and self.levels is not None and self.valid_rows > 0:
            if self.show_marks and self.newest_s is not None and self.marks:
                self._paint_marks()
            self._compose()
            self._sync_call_labels()
            self._sync_count_labels()
            self.wf_plot.getAxis("left").picture = None     # UTC ticks move with the rows
            self.wf_plot.getAxis("left").update()
            self.dirty = False
