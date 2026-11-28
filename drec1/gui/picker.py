"""Dialog for choosing one receiver when several are connected."""

from PySide6 import QtWidgets


def pick_device(found):
    """Show the receivers in found and return the chosen Found, or None if the dialog is cancelled.
    A QApplication must already exist."""
    dlg = QtWidgets.QDialog()
    dlg.setWindowTitle("Choose receiver")
    layout = QtWidgets.QVBoxLayout(dlg)
    layout.addWidget(QtWidgets.QLabel("More than one receiver is connected. Choose one to use:"))
    lst = QtWidgets.QListWidget()
    for f in found:
        lst.addItem(f.label)
    lst.setCurrentRow(0)
    lst.itemDoubleClicked.connect(lambda _item: dlg.accept())
    layout.addWidget(lst)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    layout.addWidget(buttons)
    dlg.resize(420, 220)
    if not dlg.exec():
        return None
    row = lst.currentRow()
    return found[row] if 0 <= row < len(found) else None
