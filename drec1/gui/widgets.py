"""Small Qt widgets: the tuned-frequency entry and the waterfall's UTC and audio-offset axes."""

import math

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets


class FreqEntry(QtWidgets.QWidget):
    """Tuned frequency in MHz as seven digits (to 100 Hz). When the frequency is not a 100 Hz step, two more digits
    (10 Hz and 1 Hz) show, so a peak found to the hertz reads exactly. Each digit has its own up and down arrow."""

    requested = QtCore.Signal(int)                      # wanted tuning frequency, Hz
    PLACES_HZ = [100_000_000, 10_000_000, 1_000_000, 100_000, 10_000, 1_000, 100, 10, 1]
    FINE_FROM = 7                                       # digits from this index on show only below 100 Hz

    def __init__(self):
        super().__init__()
        self._hz = 0
        font = QtGui.QFont("monospace")
        font.setPointSize(14)
        font.setBold(True)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.digits = []
        self.columns = []
        for i, place in enumerate(self.PLACES_HZ):
            if i == 3:                                  # decimal point after the MHz digits
                dot = QtWidgets.QLabel(".")
                dot.setFont(font)
                lay.addWidget(dot)
            col = QtWidgets.QVBoxLayout()
            col.setSpacing(0)
            col.setContentsMargins(0, 0, 0, 0)
            up = QtWidgets.QToolButton()
            up.setArrowType(QtCore.Qt.ArrowType.UpArrow)
            lab = QtWidgets.QLabel("0")
            lab.setFont(font)
            lab.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            dn = QtWidgets.QToolButton()
            dn.setArrowType(QtCore.Qt.ArrowType.DownArrow)
            col.addWidget(up)
            col.addWidget(lab)
            col.addWidget(dn)
            up.clicked.connect(lambda _=False, p=place: self._step(p))
            dn.clicked.connect(lambda _=False, p=place: self._step(-p))
            box = QtWidgets.QWidget()
            box.setLayout(col)
            lay.addWidget(box)
            self.digits.append(lab)
            self.columns.append(box)
        lay.addWidget(QtWidgets.QLabel("MHz"))
        lay.addStretch(1)
        self._show_fine(False)

    def _show_fine(self, on):
        for box in self.columns[self.FINE_FROM:]:
            box.setVisible(on)

    def set_hz(self, hz):
        """Show the tuned frequency on the digits: 100 Hz steps, or 1 Hz when it is not a 100 Hz step."""
        self._hz = int(hz)
        fine = self._hz % 100 != 0
        self._show_fine(fine)
        text = f"{self._hz:09d}" if fine else f"{round(self._hz / 100):07d}"
        for lab, ch in zip(self.digits, text):
            lab.setText(ch)

    def _step(self, delta_hz):
        self.requested.emit(self._hz + delta_hz)


class AudioOffsetAxis(pg.AxisItem):
    """Top axis of the waterfall: audio offset in Hz from the tuned (dial) frequency."""

    def __init__(self):
        super().__init__("top")
        self.tune_hz = 0.0
        self._step = 1.0                                # Hz between ticks, set by tickValues
        self.enableAutoSIPrefix(False)

    def tickValues(self, minVal, maxVal, size):
        """Ticks on round offsets from the tuned frequency (0, 50, 100 Hz ...), not on round absolute
        frequencies. The step is 1, 2 or 5 times a power of ten, as many as the axis width has room for."""
        lo = minVal * 1e3 - self.tune_hz                # offsets in Hz; values are in kHz
        hi = maxVal * 1e3 - self.tune_hz
        if not hi > lo:
            return []
        widest = max(len(f"{lo:.0f}"), len(f"{hi:.0f}"))
        room = max(2.0, size / (widest * 8.0 + 30.0))  # labels that fit side by side
        raw = (hi - lo) / room
        mag = 10.0 ** math.floor(math.log10(raw))
        step = next((m * mag for m in (1.0, 2.0, 5.0, 10.0) if m * mag >= raw), 10.0 * mag)
        self._step = step
        k0 = math.ceil(lo / step)
        k1 = math.floor(hi / step)
        vals = [(self.tune_hz + k * step) / 1e3 for k in range(k0, k1 + 1)]
        return [(step / 1e3, vals)]

    def tickStrings(self, values, scale, spacing):
        step = getattr(self, "_step", 1.0)
        dec = 0 if step >= 1.0 else min(3, -math.floor(math.log10(step)))
        out = []
        for v in values:                                # values are in kHz
            off = v * 1e3 - self.tune_hz
            if abs(off) < step * 1e-6:
                off = 0.0                               # no "-0"
            out.append(f"{off:.{dec}f}")
        return out


def utc_tick_values(ref, lo, hi):
    """Ticks for a waterfall y range lo..hi (seconds, 0 = the newest row at wall time ref), placed on
    whole seconds past the UTC minute. Returns (step_s, y values)."""
    span = abs(hi - lo)
    step = next((s for s in (1, 2, 5, 10, 15, 30, 60) if span / s <= 12), 60)
    w = math.ceil((ref + min(lo, hi)) / step) * step
    vals = []
    while w <= ref + max(lo, hi):
        vals.append(w - ref)
        w += step
    return step, vals


class UtcSecondsAxis(pg.AxisItem):
    """Left axis of the waterfall: seconds past the UTC minute. The axis is anchored to the newest
    row's wall-clock time, so the ticks move down with the rows."""

    def __init__(self, ref_fn):
        super().__init__("left")
        self.ref_fn = ref_fn
        self._ref = 0.0
        self.enableAutoSIPrefix(False)

    def tickValues(self, minVal, maxVal, size):
        self._ref = float(self.ref_fn())
        step, vals = utc_tick_values(self._ref, minVal, maxVal)
        return [(step, vals)]

    def tickStrings(self, values, scale, spacing):
        return [f"{int(round(self._ref + v)) % 60:02d}" for v in values]
