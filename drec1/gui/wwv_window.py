"""WWV timing table window: one row per UTC minute."""

import csv
import io
import os
import time
from collections import deque
from datetime import datetime

import numpy as np
from PySide6 import QtCore, QtWidgets

from drec1.dsp.wwv import wwv_ms, wwv_tones


class WwvStatsWindow(QtWidgets.QWidget):
    """WWV timing: one row per UTC minute, newest first. Updated as each minute completes."""

    COLUMNS = ["UTC", "Clock offset (ms)", "Marks", "Tick med (ms)", "Marker (ms)", "100 Hz edge (ms)",
               "100 Hz contrast", "Carrier (Hz)",
               "Carrier (ppm)", "Carrier SNR (dB)", "Tone (dB)", "Tones",
               "Time code (UTC)"]
    MAX_ROWS = 1440

    def __init__(self, capture_fn=None, onset_log_fn=None):
        super().__init__(None, QtCore.Qt.Window)
        self.capture_fn = capture_fn
        self.onset_log_fn = onset_log_fn
        self.setWindowTitle("WWV timing")
        self.resize(1040, 480)
        self.recent = deque(maxlen=10)           # clock offsets (ms) of the latest minutes
        self.summary = QtWidgets.QLabel("No minutes yet")
        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        note = QtWidgets.QLabel("Clock: positive means this computer's clock is ahead of UTC. "
                                "Includes USB and buffer latency and propagation delay.")
        btn_copy = QtWidgets.QPushButton("Copy CSV")
        btn_copy.clicked.connect(self.copy_csv)
        btn_save = QtWidgets.QPushButton("Save CSV...")
        btn_save.clicked.connect(self.save_csv)
        btn_cap = QtWidgets.QPushButton("Save 10 s...")
        btn_cap.clicked.connect(self.save_capture)
        btn_clear = QtWidgets.QPushButton("Clear")
        btn_clear.clicked.connect(self.clear)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.summary, 1)
        top.addWidget(btn_copy)
        top.addWidget(btn_save)
        top.addWidget(btn_cap)
        top.addWidget(btn_clear)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addLayout(top)
        lay.addWidget(self.table)
        lay.addWidget(note)
        self.cap_msg = QtWidgets.QLabel("")
        lay.addWidget(self.cap_msg)
        chk = QtWidgets.QCheckBox("Log every onset to CSV (debugging)")
        chk.setChecked(False)
        chk.toggled.connect(lambda on: self.onset_log_fn and self.onset_log_fn(on))
        lay.addWidget(chk)

    def clear(self):
        """Empty the minute table and the clock-offset summary."""
        self.recent.clear()
        self.table.setRowCount(0)
        self.summary.setText("No minutes yet")

    def add(self, rec, mhz):
        car = rec["carrier"]
        vals = [
            time.strftime("%H:%M", time.gmtime(rec["wall"])),
            wwv_ms(rec.get("clock_full_ms")),
            str(rec["n"]),
            wwv_ms(rec["tick_ms"]),
            wwv_ms(rec["marker_ms"]),
            wwv_ms(rec.get("frame100_ms")),
            "--" if rec.get("frame100_contrast") is None else f"{rec['frame100_contrast']:.2f}",
            "--" if car is None else f"{car['hz']:+.2f}",
            "--" if car is None else f"{car['ppm']:+.3f}",
            "--" if car is None else f"{car['snr']:+.1f}",
            "--" if rec["tone_db"] is None else f"{rec['tone_db']:.1f}",
            wwv_tones(rec),
            rec.get("tc_time") or "--",
        ]
        self.table.insertRow(0)
        for col, v in enumerate(vals):
            self.table.setItem(0, col, QtWidgets.QTableWidgetItem(v))
        while self.table.rowCount() > self.MAX_ROWS:
            self.table.removeRow(self.table.rowCount() - 1)
        if rec.get("clock_full_ms") is not None:
            self.recent.append(rec["clock_full_ms"])
        if self.recent:
            r = list(self.recent)
            cs = ("" if car is None else
                  f"   Carrier {car['hz']:+.2f} Hz ({car['ppm']:+.3f} ppm), SNR {car['snr']:+.1f} dB")
            self.summary.setText(
                f"{mhz:.3f} MHz   Clock offset last {r[-1]:+.1f} ms, median of last {len(r)} min "
                f"{float(np.median(r)):+.1f} ms, range {min(r):+.1f} to {max(r):+.1f} ms{cs}")


    def _table_csv(self):
        """The whole table as CSV text, oldest minute first."""
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(self.COLUMNS)
        for row in reversed(range(self.table.rowCount())):
            w.writerow([self.table.item(row, c).text() if self.table.item(row, c) else ""
                        for c in range(len(self.COLUMNS))])
        return buf.getvalue()

    def copy_csv(self):
        QtWidgets.QApplication.clipboard().setText(self._table_csv())

    def save_csv(self):
        default = os.path.join(os.getcwd(), datetime.now().strftime("wwv_%Y%m%d_%H%M%S.csv"))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save WWV timing table",
                                                        default, "CSV files (*.csv)")
        if path:
            with open(path, "w", newline="") as f:
                f.write(self._table_csv())


    def save_capture(self):
        if self.capture_fn is None:
            self.cap_msg.setText("Capture not available")
            return
        try:
            paths = self.capture_fn()
            self.cap_msg.setText("Saved " + "   ".join(os.path.basename(p) for p in paths))
        except Exception as e:
            self.cap_msg.setText(f"Capture failed: {e}")
