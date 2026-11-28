"""FM level plot: comb level against time, with the key threshold and decoded characters."""

import os
import time
from datetime import datetime, timezone

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from drec1.dsp.morse import CW_TRACE_S


FM_PLOT_PERIOD_S = 0.2                           # redraw interval of the FM level plot


class FmLevelPlot(QtWidgets.QWidget):
    """Window with the FM comb level against time for the last CW_TRACE_S seconds, the key threshold
    with its hysteresis band, the key-up level, and a green mark at the bottom where key is down."""

    def __init__(self):
        super().__init__(None)
        self.setWindowFlags(QtCore.Qt.WindowType.Window)
        self.setWindowTitle("FM level")
        self.t_last = 0.0
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time relative to newest sample", units="s")
        self.plot.setLabel("left", "Comb level", units="dB (uncalibrated)")
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.legend = self.plot.addLegend(brush=pg.mkBrush(0, 0, 0, 191))   # 75% black behind the legend
        self.legend.setZValue(10)                  # drawn over the trace lines
        self.lev = self.plot.plot(pen=pg.mkPen("c", width=1), name="comb level")
        self.key = self.plot.plot(pen=pg.mkPen("g", width=3), name="key down")
        self.thr = self.plot.plot(pen=pg.mkPen("y", width=1), name="midpoint")
        self.thr_hi = self.plot.plot(pen=pg.mkPen("g", width=1, style=QtCore.Qt.PenStyle.DashLine),
                                     name="key-down mean")
        self.thr_lo = self.plot.plot(pen=pg.mkPen((160, 160, 160), width=1,
                                                  style=QtCore.Qt.PenStyle.DashLine), name="key-up mean")
        self.noise = self.plot.plot(pen=pg.mkPen((160, 160, 160), width=1,
                                                 style=QtCore.Qt.PenStyle.DotLine), name="noise floor")
        self.marks = []                               # (absolute sample, TextItem) for decoded characters
        self.btn_save = QtWidgets.QPushButton("Save PNG")
        self.btn_save.clicked.connect(self.save_png)
        self.status = QtWidgets.QLabel("")
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(self.status, 1)
        bar.addWidget(self.btn_save)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.plot, 1)
        lay.addLayout(bar)
        self.resize(900, 380)

    def update_from(self, dec, total):
        """Redraw from the decoder's trace, at most every FM_PLOT_PERIOD_S."""
        now = time.monotonic()
        if now - self.t_last < FM_PLOT_PERIOD_S or len(dec.trace) < 2:
            return
        self.t_last = now
        a = np.asarray(dec.trace, dtype=np.float64)
        t = (a[:, 0] - total) / dec.rate
        lev, mid, noise, on = a[:, 1], a[:, 2], a[:, 3], a[:, 4] > 0.5
        mu0, mu1 = a[:, 5], a[:, 6]
        hi, lo = float(np.max(lev)), float(np.min(lev))
        self.lev.setData(t, lev)
        # key-down is a short horizontal mark just above the bottom edge; nothing is drawn when key is up
        self.key.setData(t, np.where(on, lo - 1.9, np.nan), connect="finite")
        self.thr.setData(t, mid)
        self.thr_hi.setData(t, mu1)
        self.thr_lo.setData(t, mu0)
        self.noise.setData(t, noise)
        self.plot.setXRange(-CW_TRACE_S, 0.0, padding=0.0)
        self.plot.setYRange(lo - 2.0, hi + 2.0, padding=0.0)
        y_txt = lo - 1.5                              # just above the key-down marks
        kept = []
        for ms, item, tx in self.marks:
            x = (ms - total) / dec.rate
            if x < -CW_TRACE_S - 0.5:
                self.plot.removeItem(item)
            else:
                item.setPos(x, y_txt)
                kept.append((ms, item, tx))
        self.marks = kept
        self.status.setText(f"key down {100.0 * np.mean(on):.0f}% of last {-t[0]:.0f} s, "
                            f"midpoint {mid[-1]:.1f} dB, key-up {mu0[-1]:.1f} dB, "
                            f"key-down {mu1[-1]:.1f} dB, noise floor {noise[-1]:.1f} dB")

    def _add_mark(self, ms, ch, tx):
        import html as _html
        item = pg.TextItem(html=f'<span style="color:#7f7;font-size:12pt;font-weight:bold">'
                                f'{_html.escape(ch)}</span>', anchor=(0.5, 1.0))
        self.plot.addItem(item)
        self.marks.append((ms, item, tx))

    def add_char(self, ev):
        """A character of a transmission still in progress, at its sample position."""
        self._add_mark(ev["sample"], ev["ch"], ev["tx"])

    def remove_tx(self, tx):
        """Remove the characters of one transmission, when it is rejected or replaced."""
        keep = []
        for ms, item, t in self.marks:
            if t == tx:
                self.plot.removeItem(item)
            else:
                keep.append((ms, item, t))
        self.marks = keep

    def add_decode(self, rec, rate):
        """Show the final characters of a decoded transmission in place of its streamed ones."""
        self.remove_tx(rec["tx"])
        for ch, t0, t1 in rec.get("char_t", []):
            self._add_mark(rec["t_first"] + 0.5 * (t0 + t1) * rate, ch, rec["tx"])

    def save_png(self):
        import pyqtgraph.exporters
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = os.path.abspath(f"fm_level_{stamp}.png")
        exp = pyqtgraph.exporters.ImageExporter(self.plot.plotItem)
        exp.parameters()["width"] = 1400
        exp.export(path)
        self.status.setText(f"Saved {os.path.basename(path)}")
