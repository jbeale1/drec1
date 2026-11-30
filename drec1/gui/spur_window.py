"""Spur map viewer: the stored spur points against frequency, the clusters they form, and the sweep log."""

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets

from drec1.dsp.spurmap import spur_clusters


class SpurMapWindow(QtWidgets.QWidget):
    def __init__(self, lines, meta, log_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Spur map")
        self.resize(950, 620)
        lo = float(meta["lo_hz"])
        hi = float(meta["hi_hz"])
        df = float(meta["df_hz"])
        clusters = spur_clusters(lines, df, lo)
        idx = np.nonzero(lines)[0]

        complete = "" if meta.get("complete", True) else "  (partial)"
        head = QtWidgets.QLabel(
            f"Made {meta.get('made_utc', '?')} UTC   rate {meta.get('rate_hz')} S/s   "
            f"FFT {meta.get('nfft')}   gain {meta.get('gain', '?')}   "
            f"windows {meta.get('windows_done')}/{meta.get('windows_total')}{complete}   "
            f"spur points {idx.size}   clusters {len(clusters)}")
        head.setWordWrap(True)

        tabs = QtWidgets.QTabWidget()

        plot = pg.PlotWidget()
        plot.setLabel("bottom", "Frequency", units="MHz")
        plot.setLabel("left", "Power", units="dB")
        plot.showGrid(x=True, y=True, alpha=0.3)
        plot.setXRange(lo / 1e6, hi / 1e6, padding=0)
        if idx.size:
            x = (lo + idx * df) / 1e6
            y = 10.0 * np.log10(np.maximum(lines[idx].astype(np.float64), 1e-30))
            plot.addItem(pg.ScatterPlotItem(x=x, y=y, size=3, pen=None, brush=pg.mkBrush(230, 140, 40, 200)))
        tabs.addTab(plot, "Spur points")

        table = QtWidgets.QTableWidget(len(clusters), 4)
        table.setHorizontalHeaderLabels(["Peak MHz", "Peak dB", "Width Hz", "Points"])
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for r, c in enumerate(clusters):
            cells = [f"{c['peak_hz'] / 1e6:.6f}", f"{c['peak_db']:.1f}", f"{c['width_hz']:.1f}", str(c["points"])]
            for col, text in enumerate(cells):
                table.setItem(r, col, QtWidgets.QTableWidgetItem(text))
        table.resizeColumnsToContents()
        tabs.addTab(table, f"Clusters ({len(clusters)})")

        log = QtWidgets.QPlainTextEdit()
        log.setReadOnly(True)
        try:
            with open(log_path) as f:
                log.setPlainText(f.read())
        except OSError:
            log.setPlainText("No sweep log beside the map.")
        tabs.addTab(log, "Sweep log")

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(head)
        layout.addWidget(tabs)
