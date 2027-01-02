"""Widgets and colours the windows share."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QGuiApplication, QPainter
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QLabel, QSizePolicy, QSlider, QSpinBox, QStyle,
                               QStyleOptionComboBox, QStylePainter)

# Each readable on its own theme's window background (4.5:1; the dots 3:1), but not on the other's.
LIGHT = {"ok": "#1e7e34", "paused": "#6b6b6b", "busy": "#a85f00", "error": "#c42b1c",
         "good": "#107c10", "bad": "#c42b1c", "hint": "#5f6368", "problem": "#8a5a00"}
DARK = {"ok": "#6ccb5f", "paused": "#9a9a9a", "busy": "#e6a23c", "error": "#ff6b6b",
        "good": "#6ccb5f", "bad": "#ff99a4", "hint": "#9aa0a6", "problem": "#e6a23c"}


def color(name: str) -> str:
    dark = QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    return (DARK if dark else LIGHT)[name]


def breakable(text: str) -> str:
    """Word wrap only breaks at spaces: let a long path break after its separators too."""
    return text.replace("\\", "\\\u200b").replace("/", "/\u200b")


class _NoWheel:
    """The mouse wheel does nothing: turned over a field to scroll, or brushed on a touchpad, it changed
    the field (in the control window at once: another translator, another capture source)."""

    def wheelEvent(self, e) -> None:  # noqa: N802
        e.ignore()


class SpinBox(_NoWheel, QSpinBox):
    pass


class DoubleSpinBox(_NoWheel, QDoubleSpinBox):
    pass


class Slider(_NoWheel, QSlider):
    pass


class ComboBox(_NoWheel, QComboBox):
    pass


class ListCombo(ComboBox):
    """A dropdown that acts at once: only what is picked from its open list counts. (With the arrow keys on
    the closed one, each press acted: it went through the translators, and opened the window picker.)"""

    SHORT = Qt.UserRole + 1  # what the closed box shows, if not the entry's whole text

    KEYS = {Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right, Qt.Key_PageUp, Qt.Key_PageDown, Qt.Key_Home,
            Qt.Key_End}

    def __init__(self) -> None:
        super().__init__()
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(10)

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if e.key() in self.KEYS or (e.text().strip() and e.text().isprintable()):  # (Esc has a text too)
            self.showPopup()
        else:
            super().keyPressEvent(e)

    def showPopup(self) -> None:  # noqa: N802
        # the list may be wider than the box: its entries say more
        view = self.view()
        view.setMinimumWidth(max(self.width(), min(700, view.sizeHintForColumn(0) + 24)))
        super().showPopup()

    def closed_text(self) -> str:
        return self.currentData(self.SHORT) or self.currentText()

    def paintEvent(self, e) -> None:  # noqa: N802
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        room = self.style().subControlRect(QStyle.CC_ComboBox, opt, QStyle.SC_ComboBoxEditField, self).width()
        opt.currentText = self.fontMetrics().elidedText(self.closed_text(), Qt.ElideRight, room - 8)
        p = QStylePainter(self)
        p.drawComplexControl(QStyle.CC_ComboBox, opt)
        p.drawControl(QStyle.CE_ComboBoxLabel, opt)


class ElidedLabel(QLabel):
    """One line, shortened in the middle to the room there is; the whole text is in the tooltip."""

    def __init__(self) -> None:
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self.setToolTip(text)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(0, super().minimumSizeHint().height())

    def shown(self) -> str:
        return self.fontMetrics().elidedText(self.text(), Qt.ElideMiddle, self.width())

    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(self.rect(), Qt.AlignLeft | Qt.AlignVCenter, self.shown())
