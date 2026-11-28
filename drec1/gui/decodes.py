"""Decode log: single or two panes, pop-out window, and the bridge from decoder threads to the GUI."""

from PySide6 import QtCore, QtGui, QtWidgets


DECODE_HISTORY_LINES = 10000    # scrollback kept in the decodes pane


class DecodeBridge(QtCore.QObject):
    """Carries decoder-thread results to the GUI thread."""
    decode = QtCore.Signal(object)
    status = QtCore.Signal(str)
    done = QtCore.Signal()
    count = QtCore.Signal(object)   # valid decodes in one slot: {"s0", "mode", "n"}


class DecodeWindow(QtWidgets.QWidget):
    """Scrollable FT8 decodes: one pane, or two (CQ calls above other messages). CQ lines are highlighted."""

    CQ_BG = QtGui.QColor(31, 92, 46)
    CQ_FG = QtGui.QColor(240, 255, 240)

    def __init__(self, parent=None):
        super().__init__(parent)
        # The single pane holds everything; the two split panes get their own subsets.
        # Every decode is appended to the single pane and to one split pane, so switching
        # modes shows the full history.
        self.view = self._make_view()
        self.view.setPlaceholderText("FT8 decodes appear here and in ALL.TXT")
        self.view_cq = self._make_view()
        self.view_other = self._make_view()

        self.split_box = QtWidgets.QWidget()
        split_lay = QtWidgets.QVBoxLayout(self.split_box)
        split_lay.setContentsMargins(0, 0, 0, 0)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        for title, view in (("CQ calls", self.view_cq), ("Other messages", self.view_other)):
            pane = QtWidgets.QWidget()
            pl = QtWidgets.QVBoxLayout(pane)
            pl.setContentsMargins(0, 0, 0, 0)
            pl.setSpacing(0)
            pl.addWidget(QtWidgets.QLabel(title))
            pl.addWidget(view)
            splitter.addWidget(pane)
        split_lay.addWidget(splitter)
        self.split_box.hide()

        self.btn_split = QtWidgets.QPushButton("Two panes")
        self.btn_split.setCheckable(True)
        self.btn_split.toggled.connect(self._set_split)
        self.btn_stats = QtWidgets.QPushButton("Stats")  # opens the per-callsign stats window (MainWindow)
        self.top_bar = QtWidgets.QWidget()           # hidden while popped out; the buttons move to that window
        top = QtWidgets.QHBoxLayout(self.top_bar)
        top.setContentsMargins(0, 0, 0, 0)
        top.addStretch(1)
        top.addWidget(self.btn_stats)
        top.addWidget(self.btn_split)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.top_bar)
        lay.addWidget(self.view)
        lay.addWidget(self.split_box)

    @staticmethod
    def _make_view():
        view = QtWidgets.QTextEdit()
        view.setReadOnly(True)
        view.document().setMaximumBlockCount(DECODE_HISTORY_LINES)
        view.setLineWrapMode(QtWidgets.QTextEdit.LineWrapMode.NoWrap)
        font = QtGui.QFont("monospace")
        font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
        view.setFont(font)
        return view

    def _set_split(self, on):
        self.view.setVisible(not on)
        self.split_box.setVisible(on)
        self.btn_split.setText("Single pane" if on else "Two panes")

    def append(self, line, is_cq):
        self._append_to(self.view, line, is_cq)
        self._append_to(self.view_cq if is_cq else self.view_other, line, is_cq)

    def _append_to(self, view, line, is_cq):
        sb = view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4
        cur = view.textCursor()
        cur.movePosition(QtGui.QTextCursor.MoveOperation.End)
        if cur.position() > 0:
            cur.setCharFormat(QtGui.QTextCharFormat())   # plain formatting for the new block
            cur.insertBlock()
        fmt = QtGui.QTextCharFormat()
        if is_cq:
            fmt.setBackground(self.CQ_BG)
            fmt.setForeground(self.CQ_FG)
            fmt.setFontWeight(QtGui.QFont.Weight.Bold)
        cur.insertText(line, fmt)
        if at_bottom:
            sb.setValue(sb.maximum())


class DecodePopout(QtWidgets.QWidget):
    """Free-floating decodes window. Closing it reports back so the pane can re-dock."""

    closed = QtCore.Signal()

    def __init__(self):
        super().__init__(None, QtCore.Qt.Window)
        self.setWindowTitle("FT8 decodes")
        self.btn_dock = QtWidgets.QPushButton("Dock")
        self.top = QtWidgets.QHBoxLayout()
        self.top.addStretch(1)
        self.top.addWidget(self.btn_dock)
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.addLayout(self.top)
        self.resize(700, 400)

    def closeEvent(self, ev):
        self.closed.emit()
        ev.accept()
