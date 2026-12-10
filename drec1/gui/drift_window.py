"""Drift window: the tracked carrier's frequency against UTC, with the last minute's fitted drift line."""

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from drec1.dsp.drift import DRIFT_FIT_S


class DriftWindow(QtWidgets.QWidget):
    """Frequency offset (Hz) from a fixed reference against UTC. The reference is the first measurement,
    rounded to 1 Hz, and is shown in the title so the offsets stay small numbers."""

    def __init__(self, clear_fn=None, follow_fn=None):
        super().__init__(None, QtCore.Qt.Window)
        self.setWindowTitle("Drift")
        self.resize(760, 420)
        self.clear_fn = clear_fn
        self.ref_hz = None
        self.readout = QtWidgets.QLabel("Waiting for a dominant peak")
        f = self.readout.font()
        f.setPointSize(f.pointSize() + 2)
        f.setBold(True)
        self.readout.setFont(f)
        self.plot = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem(orientation="bottom", utcOffset=0)})
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("bottom", "UTC")
        self.plot.setLabel("left", "Offset", units="Hz")
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.curve = self.plot.plot(pen=None, symbol="o", symbolSize=3, symbolPen=None,
                                    symbolBrush=(0, 200, 255))
        self.fit = self.plot.plot(pen=pg.mkPen((255, 160, 0), width=2))
        self.chk_follow = QtWidgets.QCheckBox("Follow carrier")
        self.chk_follow.setChecked(True)
        self.chk_follow.setToolTip("Keep the carrier in the centre column: the window, dial and audio move with it")
        if follow_fn is not None:
            self.chk_follow.toggled.connect(follow_fn)
        btn_clear = QtWidgets.QPushButton("Clear")
        btn_clear.clicked.connect(self._clear)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.readout, 1)
        top.addWidget(self.chk_follow)
        top.addWidget(btn_clear)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(top)
        lay.addWidget(self.plot, 1)

    def set_follow(self, on):
        self.chk_follow.blockSignals(True)
        self.chk_follow.setChecked(on)
        self.chk_follow.blockSignals(False)

    def _clear(self):
        if self.clear_fn is not None:
            self.clear_fn()
        self.ref_hz = None
        self.curve.setData([], [])
        self.fit.setData([], [])

    def set_readout(self, text):
        self.readout.setText(text)

    def update_from(self, points, fit):
        """points: sequence of (epoch, freq_hz). fit: DriftTracker.rate_fit() result or None."""
        if not self.isVisible() or not points:
            return
        if self.ref_hz is None:
            self.ref_hz = round(points[0][1])
            self.plot.setLabel("left", f"Offset from {self.ref_hz / 1e6:.6f} MHz", units="Hz")
        t = np.fromiter((p[0] for p in points), dtype=np.float64, count=len(points))
        f = np.fromiter((p[1] for p in points), dtype=np.float64, count=len(points)) - self.ref_hz
        self.curve.setData(t, f)
        if fit is None:
            self.fit.setData([], [])
            return
        rate_min, f_end, _rms, _n, span = fit
        t1 = t[-1]
        t0 = t1 - min(span, DRIFT_FIT_S)
        slope = rate_min / 60.0
        y1 = f_end - self.ref_hz
        self.fit.setData([t0, t1], [y1 - slope * (t1 - t0), y1])
