"""FT8 per-callsign statistics window."""

import time

from PySide6 import QtCore, QtGui, QtWidgets

from drec1.ft8.messages import MY_GRID, grid_distance_miles


class _SortItem(QtWidgets.QTableWidgetItem):
    """Table cell whose sort order comes from a separate key (number or text), not its display text."""

    def __init__(self, text, key):
        super().__init__(text)
        self.key = key

    def __lt__(self, other):
        return self.key < other.key


class StatsWindow(QtWidgets.QWidget):
    """Per-callsign FT8 packet statistics. Sortable by any column; refreshed while visible."""

    COLUMNS = ["Call", "First (UTC)", "Last (UTC)", "Total", "CQ", "2way",
               "Min dB", "Max dB", "Avg dB", "Grid", "Distance (mi)"]
    SUMMARY = ["Decodes", "Calls", "CQs", "2-way", "Hours"]
    TITLE_FG = QtGui.QColor(190, 190, 190)     # header titles: bold, but not full white

    def __init__(self, source, clear_fn=None, hours_fn=None):
        super().__init__(None, QtCore.Qt.Window)
        self.source = source            # callable returning (stats dict, mode)
        self.clear_fn = clear_fn        # empties the owner's stats; the table is rebuilt after it
        self.hours_fn = hours_fn        # hours spent in the decode mode this run (clock stops outside it)
        self.setWindowTitle("FT8 stats")
        self.resize(860, 480)
        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        bold = self.table.horizontalHeader().font()
        bold.setBold(True)                          # bold titles set the column widths
        for i in range(len(self.COLUMNS)):
            self.table.horizontalHeaderItem(i).setFont(bold)
            self.table.horizontalHeaderItem(i).setForeground(QtGui.QBrush(self.TITLE_FG))
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setSortingEnabled(True)
        self.table.sortItems(3, QtCore.Qt.SortOrder.DescendingOrder)     # busiest senders first
        header = self.table.horizontalHeader()
        # The Windows native style ignores per-section background brushes, so the sorted column's
        # highlight disappeared (white title on a light header). Fusion paints it on every platform.
        self._header_style = QtWidgets.QStyleFactory.create("Fusion")
        header.setStyle(self._header_style)
        header.sortIndicatorChanged.connect(self._mark_sort_column)
        self._mark_sort_column(3, QtCore.Qt.SortOrder.DescendingOrder)
        self.table.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu)
        self.summary_vals = {}
        summary = QtWidgets.QHBoxLayout()
        for name in self.SUMMARY:
            val = QtWidgets.QLabel("0")
            summary.addWidget(QtWidgets.QLabel(name + ":"))
            summary.addWidget(val)
            summary.addSpacing(14)
            self.summary_vals[name] = val
        summary.addStretch(1)
        btn_clear = QtWidgets.QPushButton("Clear")
        btn_clear.clicked.connect(self.clear)
        summary.addWidget(btn_clear)
        summary_box = QtWidgets.QWidget()
        summary_box.setLayout(summary)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        splitter.addWidget(summary_box)
        splitter.addWidget(self.table)
        splitter.setStretchFactor(1, 1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(splitter)
        self.dirty = False
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._refresh_if_due)
        self.timer.start(1000)          # new decodes are batched into at most one rebuild per second

    def changeEvent(self, ev):
        # Losing focus (clicking into another window) drops the orange row highlight.
        if ev.type() == QtCore.QEvent.Type.WindowDeactivate:
            self.table.clearSelection()
        super().changeEvent(ev)

    def _context_menu(self, pos):
        item = self.table.itemAt(pos)
        if item is None or item.column() != 0:          # Call column only
            return
        call = item.text()
        menu = QtWidgets.QMenu(self)
        menu.addAction("Look up on QRZ.com",
                       lambda: QtGui.QDesktopServices.openUrl(
                           QtCore.QUrl(f"https://www.qrz.com/db/{call}")))
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def mark_dirty(self):
        self.dirty = True

    def clear(self):
        if self.clear_fn is not None:
            self.clear_fn()
        self.rebuild()

    def _refresh_if_due(self):
        if self.dirty and self.isVisible():
            self.rebuild()
        elif self.isVisible():
            self._show_hours()          # the hours advance between decodes too

    def _show_hours(self):
        hours = self.hours_fn() if self.hours_fn is not None else 0.0
        self.summary_vals["Hours"].setText(f"{hours:.1f}")

    def _mark_sort_column(self, col, order):
        """Highlight the sorted column's title instead of drawing a sort arrow, which would not fit."""
        pal = self.table.palette()
        for i in range(self.table.columnCount()):
            item = self.table.horizontalHeaderItem(i)
            if i == col:
                item.setBackground(pal.highlight())
                item.setForeground(pal.highlightedText())
            else:
                item.setData(QtCore.Qt.ItemDataRole.BackgroundRole, None)
                item.setForeground(QtGui.QBrush(self.TITLE_FG))

    def rebuild(self):
        stats, mode = self.source()
        self.dirty = False
        self.setWindowTitle(f"{mode} stats" if mode else "FT8 stats")
        self.table.setSortingEnabled(False)     # rows must not move while they are being filled
        self.table.setRowCount(len(stats))
        two_total = 0                   # summed over rows: each 2-way contact is counted twice
        for row, (call, s) in enumerate(stats.items()):
            total = s["total"]
            avg = s["snr_sum"] / total
            grid = s["grid"] or ""
            miles = grid_distance_miles(MY_GRID, grid) if grid else None
            # 2way: partners this call sent a report to that also sent one back to it
            two_way = sum(1 for p in s["rpt_to"] if call in stats.get(p, {}).get("rpt_to", ()))
            two_total += two_way
            cells = [
                _SortItem(call, call),
                _SortItem(time.strftime("%H:%M:%S", time.gmtime(s["first"])), s["first"]),
                _SortItem(time.strftime("%H:%M:%S", time.gmtime(s["last"])), s["last"]),
                _SortItem(str(total), total),
                _SortItem(str(s["cq"]), s["cq"]),
                _SortItem(str(two_way), two_way),
                _SortItem(f"{s['snr_min']:+d}", s["snr_min"]),
                _SortItem(f"{s['snr_max']:+d}", s["snr_max"]),
                _SortItem(f"{avg:+.1f}", avg),
                _SortItem(grid, grid),
                _SortItem(f"{miles:.0f}" if miles is not None else "",
                          miles if miles is not None else -1.0),
            ]
            for col, item in enumerate(cells):
                self.table.setItem(row, col, item)
        totals = {
            "Decodes": sum(s["total"] for s in stats.values()),
            "Calls": len(stats),
            "CQs": sum(s["cq"] for s in stats.values()),
            "2-way": two_total // 2,
        }
        for name, value in totals.items():
            self.summary_vals[name].setText(f"{value:,}")
        self._show_hours()
        self.table.resizeColumnsToContents()
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSortIndicatorShown(False)   # re-enabling sorting turns it on
