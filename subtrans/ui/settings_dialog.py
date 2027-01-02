"""Small settings window (opened from the tray or the control window)."""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout, QWidget)

from ..config import Config
from ..translate import (BACKEND_LABELS, BACKENDS, CLAUDE_MODELS, DEEPSEEK_MODELS, create_translator, find_models,
                         model_label)
from ..translate.base import LANG_NAMES
from .widgets import ComboBox, DoubleSpinBox, Slider, SpinBox, breakable, color


class SettingsDialog(QDialog):
    def __init__(self, cfg: Config, monitors: list[str], parent=None, cache_lines=None, clear_cache=None) -> None:
        """cache_lines() -> number of cached translations; clear_cache() -> clears them (asks first)."""
        super().__init__(parent)
        self.cfg = cfg
        self._cache_lines = cache_lines
        self._clear_cache = clear_cache
        self._status_ok = True
        self.setWindowTitle("Subtitle Translator - Settings")
        self.setWindowFlag(Qt.WindowStaysOnTopHint)
        form = self._form = QFormLayout()

        self.monitor = ComboBox()
        self.monitor.addItems(monitors)
        # (the setting may be a monitor that is unplugged)
        self.monitor.setCurrentIndex(max(0, min(cfg.capture.monitor - 1, len(monitors) - 1)))
        form.addRow("Monitor (whole-screen capture)", self.monitor)

        self.interval = DoubleSpinBox()
        self.interval.setRange(0.1, 3.0)
        self.interval.setSingleStep(0.05)
        self.interval.setSuffix(" s")
        self.interval.setValue(cfg.capture.interval_s)
        self.interval.setToolTip("How often the screen is scanned. On a moving picture, reading the whole screen takes "
                                 "about 0.3 s, and that sets the pace: a shorter interval only finds new lines sooner "
                                 "on a still picture. Longer saves processor time, and translations come later. "
                                 "While it is locked to the subtitles, capture.locked_interval_s in config.yaml "
                                 "counts instead.")
        form.addRow("OCR interval", self.interval)

        self.method = ComboBox()
        self.method.addItem("Standard (mss)", "mss")
        self.method.addItem("Fast (DXGI, dxcam)", "dxcam")
        self.method.setCurrentIndex(max(0, self.method.findData(cfg.capture.method)))
        self.method.setToolTip("Fast grabs the screen in about 9 ms instead of about 60 ms. "
                               "It falls back to standard capture for anything it can't grab.")
        form.addRow("Capture method", self.method)

        t = cfg.translate
        self.backend = ComboBox()
        for b in BACKENDS:
            self.backend.addItem(BACKEND_LABELS[b], b)
        self._select(self.backend, t.backend)
        self.backend_status = QLabel()
        self.backend_status.setWordWrap(True)  # e.g. "llama-server not found at <long path>"
        form.addRow("Translator", self.backend)
        form.addRow("", self.backend_status)

        self.local_model = ComboBox()
        for m in find_models():
            self.local_model.addItem(model_label(m), m)
        self._select(self.local_model, t.local.model, model_label(t.local.model))
        form.addRow("Local model", self.local_model)

        self.local_gpu = QCheckBox("Run the local model on the GPU (Vulkan)")
        self.local_gpu.setChecked(t.local.gpu_layers > 0)
        self.local_gpu.setToolTip("Much faster on a dedicated graphics card; on a laptop's built-in "
                                  "graphics it can be slower than the CPU. Saved for this PC only.")
        form.addRow("", self.local_gpu)

        self.claude_model = ComboBox()
        self.claude_model.setEditable(True)
        self.claude_model.addItems(CLAUDE_MODELS)
        self.claude_model.setCurrentText(t.claude.model)
        form.addRow("Claude model", self.claude_model)

        self.deepseek_model = ComboBox()
        self.deepseek_model.setEditable(True)
        self.deepseek_model.addItems(DEEPSEEK_MODELS)
        self.deepseek_model.setCurrentText(t.deepseek.model)
        form.addRow("DeepSeek model", self.deepseek_model)

        self.target = ComboBox()
        for code, name in LANG_NAMES.items():
            self.target.addItem(name, code)
        self._select(self.target, t.target_lang, t.target_lang)
        form.addRow("Target language", self.target)

        self.font_size = SpinBox()
        self.font_size.setRange(10, 96)
        self.font_size.setValue(cfg.overlay.font_size)
        form.addRow("Font size (bottom of the screen)", self.font_size)

        self.follow_size = SpinBox()
        self.follow_size.setRange(20, 150)
        self.follow_size.setSingleStep(5)
        self.follow_size.setSuffix(" %")
        self.follow_size.setValue(round(cfg.overlay.follow_font_scale * 100))
        self.follow_size.setToolTip(f"How large the English is, next to the Chinese line it covers. Always from "
                                    f"{cfg.overlay.follow_min_font} to {cfg.overlay.follow_max_font} px "
                                    "(follow_min_font and follow_max_font in config.yaml)")
        form.addRow("Font size (on the subtitle)", self.follow_size)

        self.opacity, self.opacity_value = self._slider("Background opacity (bottom of the screen)", cfg.overlay.opacity)
        self.cover_opacity, self.cover_opacity_value = self._slider("Background opacity (on the subtitle)",
                                                                    cfg.overlay.cover_opacity)

        self.transparent = QCheckBox("Transparent background (outlined text only)")
        self.transparent.setChecked(cfg.overlay.transparent_bg)
        form.addRow("", self.transparent)

        self.show_orig = QCheckBox("Also show the recognised Chinese line")
        self.show_orig.setChecked(cfg.overlay.show_original)
        form.addRow("", self.show_orig)

        self.cache_label = None
        if cache_lines is not None and clear_cache is not None:
            row = QHBoxLayout()
            self.cache_label = QLabel()
            self.cache_btn = QPushButton("Clear", clicked=self._on_clear_cache)
            self.cache_btn.setToolTip("Forget saved translations; lines are translated again when they next appear")
            row.addWidget(self.cache_label, 1)
            row.addWidget(self.cache_btn)
            form.addRow("Translation cache", row)
            self.refresh_cache_label()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        note = QLabel("API keys are read from environment variables: DEEPL_AUTH_KEY, ANTHROPIC_API_KEY, "
                      "DEEPSEEK_API_KEY. Heuristics and hotkeys live in config.yaml.")
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addStretch(1)
        lay.addWidget(buttons)

        # config key -> (what apply() reports as changed, its value as set here; None: leave it alone)
        self._values = {
            "capture.monitor": ("capture", lambda: self.monitor.currentIndex() + 1),
            "capture.interval_s": ("capture", lambda: round(self.interval.value(), 2)),
            "capture.method": ("capture", self.method.currentData),
            "translate.backend": ("translator", self.backend.currentData),
            "translate.local.model": ("translator", self.local_model.currentData),
            "translate.local.gpu_layers": ("translator", lambda: 99 if self.local_gpu.isChecked() else 0),  # 99 = all
            "translate.claude.model": ("translator", lambda: self.claude_model.currentText().strip() or None),
            "translate.deepseek.model": ("translator", lambda: self.deepseek_model.currentText().strip() or None),
            "translate.target_lang": ("translator", self.target.currentData),
            "overlay.font_size": ("overlay", self.font_size.value),
            "overlay.follow_font_scale": ("overlay", lambda: round(self.follow_size.value() / 100, 2)),
            "overlay.opacity": ("overlay", lambda: round(self.opacity.value() / 100, 2)),
            "overlay.cover_opacity": ("overlay", lambda: round(self.cover_opacity.value() / 100, 2)),
            "overlay.transparent_bg": ("overlay", self.transparent.isChecked),
            "overlay.show_original": ("overlay", self.show_orig.isChecked),
        }
        self._shown = self._read()

        self.setMinimumWidth(520)
        self.backend.currentIndexChanged.connect(self._backend_chosen)
        self.local_model.currentIndexChanged.connect(self._backend_chosen)
        QGuiApplication.styleHints().colorSchemeChanged.connect(self._color_status)
        self._backend_chosen()

    @staticmethod
    def _select(combo: ComboBox, value: str, label: str | None = None) -> None:
        """Select ``value``; one from config.yaml that isn't in the list is added to it."""
        if combo.findData(value) < 0:
            combo.addItem(label or value, value)
        combo.setCurrentIndex(combo.findData(value))

    def _slider(self, text: str, value: float) -> tuple[Slider, QLabel]:
        slider, shown = Slider(Qt.Horizontal), QLabel()
        slider.setRange(0, 100)
        slider.valueChanged.connect(lambda v: shown.setText(f"{v} %"))
        shown.setMinimumWidth(shown.fontMetrics().horizontalAdvance("100 %"))  # the slider keeps its length
        shown.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        slider.setValue(round(value * 100))
        shown.setText(f"{slider.value()} %")  # (0 is what it was: no signal)
        row = QHBoxLayout()
        row.addWidget(slider, 1)
        row.addWidget(shown)
        self._form.addRow(text, row)
        self._form.labelForField(row).setBuddy(slider)
        return slider, shown

    def refresh_cache_label(self) -> None:
        if self.cache_label is not None:
            n = self._cache_lines()
            self.cache_label.setText(f"{n} saved translation{'s' if n != 1 else ''}")
            self.cache_btn.setEnabled(n > 0)

    def _on_clear_cache(self) -> None:
        self._clear_cache(self)
        self.refresh_cache_label()

    def _backend_chosen(self) -> None:
        backend = self.backend.currentData()
        for owner, fields in {"local": (self.local_model, self.local_gpu), "claude": (self.claude_model,),
                              "deepseek": (self.deepseek_model,)}.items():
            for w in fields:  # the others keep their values
                w.setEnabled(owner == backend)
                label = self._form.labelForField(w)
                if isinstance(label, QWidget):
                    label.setEnabled(owner == backend)
        self._update_status(backend)

    def _update_status(self, backend: str) -> None:
        try:
            t = self.cfg.translate
            probe = replace(t, backend=backend, local=replace(t.local, model=self.local_model.currentData()))
            ok, why = create_translator(probe).available()
        except Exception as e:  # noqa: BLE001
            ok, why = False, str(e)
        self._status_ok = ok
        self.backend_status.setText(breakable(("OK" if ok else "Not available") + (f": {why}" if why else "")))
        self._color_status()
        self._fit()

    def _color_status(self) -> None:
        self.backend_status.setStyleSheet(f"color: {color('good' if self._status_ok else 'bad')}")

    def _fit(self) -> None:
        """The height everything needs. (A label that wraps to more lines doesn't make a window grow: the end
        of the status text, which says what to do, was cut off.)"""
        lay = self.layout()
        lay.activate()
        width = max(self.width() if self.isVisible() else 0, lay.minimumSize().width(), self.minimumWidth())
        self.resize(width, lay.totalHeightForWidth(width))

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        self._fit()

    def _read(self) -> dict:
        return {key: value() for key, (_, value) in self._values.items()}

    def apply(self) -> dict[str, bool]:
        """Write what was changed here into the config (as state.json overrides). Returns what changed.

        Only that: a number from config.yaml can be outside a field's range or finer than its steps, and what
        the field makes of it would be saved over it. And the rest may have been changed elsewhere meanwhile."""
        changed = {"capture": False, "translator": False, "overlay": False}
        now = self._read()
        for key, (group, _) in self._values.items():
            if now[key] is not None and now[key] != self._shown[key] and now[key] != self.cfg.get(key):
                self.cfg.set(key, now[key])
                changed[group] = True
        self._shown = now
        return changed
