"""Small settings window (opened from the tray)."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QLabel, QPushButton, QSlider, QSpinBox, QVBoxLayout)

from ..config import Config
from ..translate import BACKENDS, CLAUDE_MODELS, DEEPSEEK_MODELS, create_translator

TARGET_LANGS = ["en", "ja", "ko", "fr", "de", "es", "pt", "ru", "vi", "it", "zh-TW"]


class SettingsDialog(QDialog):
    def __init__(self, cfg: Config, monitors: list[str], parent=None, cache_lines=None, clear_cache=None) -> None:
        """cache_lines() -> number of cached translations; clear_cache() -> clears them (asks first)."""
        super().__init__(parent)
        self.cfg = cfg
        self._cache_lines = cache_lines
        self._clear_cache = clear_cache
        self.setWindowTitle("Subtitle Translator - Settings")
        self.setWindowFlag(Qt.WindowStaysOnTopHint)
        form = QFormLayout()

        self.monitor = QComboBox()
        self.monitor.addItems(monitors)
        self.monitor.setCurrentIndex(max(0, min(cfg.capture.monitor - 1, len(monitors) - 1)))
        self._monitor_shown = self.monitor.currentIndex()  # may differ from the setting if one is unplugged
        form.addRow("Monitor (whole-screen capture)", self.monitor)

        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.1, 3.0)
        self.interval.setSingleStep(0.05)
        self.interval.setSuffix(" s")
        self.interval.setValue(cfg.capture.interval_s)
        form.addRow("OCR interval", self.interval)

        self.method = QComboBox()
        self.method.addItem("Standard (mss)", "mss")
        self.method.addItem("Fast (DXGI, dxcam)", "dxcam")
        self.method.setCurrentIndex(max(0, self.method.findData(cfg.capture.method)))
        self.method.setToolTip("Fast grabs the screen in about 9 ms instead of about 60 ms. "
                               "It falls back to standard capture for anything it can't grab.")
        form.addRow("Capture method", self.method)

        self.backend = QComboBox()
        self.backend.addItems(BACKENDS)
        self.backend.setCurrentText(cfg.translate.backend)
        self.backend_status = QLabel()
        self.backend_status.setWordWrap(True)  # e.g. "llama-server not found at <long path>"
        self.backend.currentTextChanged.connect(self._update_status)
        form.addRow("Translator", self.backend)
        form.addRow("", self.backend_status)

        self.local_gpu = QCheckBox("Run the local model on the GPU (Vulkan)")
        self.local_gpu.setChecked(cfg.translate.local.gpu_layers > 0)
        self.local_gpu.setToolTip("Much faster on a dedicated graphics card; on a laptop's built-in "
                                  "graphics it can be slower than the CPU. Saved for this PC only.")
        form.addRow("", self.local_gpu)

        self.claude_model = QComboBox()
        self.claude_model.setEditable(True)
        self.claude_model.addItems(CLAUDE_MODELS)
        self.claude_model.setCurrentText(cfg.translate.claude.model)
        form.addRow("Claude model", self.claude_model)

        self.deepseek_model = QComboBox()
        self.deepseek_model.setEditable(True)
        self.deepseek_model.addItems(DEEPSEEK_MODELS)
        self.deepseek_model.setCurrentText(cfg.translate.deepseek.model)
        form.addRow("DeepSeek model", self.deepseek_model)

        self.target = QComboBox()
        self.target.setEditable(True)
        self.target.addItems(TARGET_LANGS)
        self.target.setCurrentText(cfg.translate.target_lang)
        form.addRow("Target language", self.target)

        self.font_size = QSpinBox()
        self.font_size.setRange(10, 96)
        self.font_size.setValue(cfg.overlay.font_size)
        form.addRow("Overlay font size", self.font_size)

        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(round(cfg.overlay.opacity * 100))
        form.addRow("Background opacity (bottom of the screen)", self.opacity)

        self.cover_opacity = QSlider(Qt.Horizontal)
        self.cover_opacity.setRange(0, 100)
        self.cover_opacity.setValue(round(cfg.overlay.cover_opacity * 100))
        form.addRow("Background opacity (on the subtitle)", self.cover_opacity)

        self.transparent = QCheckBox("Transparent background (outlined text only)")
        self.transparent.setChecked(cfg.overlay.transparent_bg)
        form.addRow("", self.transparent)

        self.show_orig = QCheckBox("Also show the recognised Chinese line")
        self.show_orig.setChecked(cfg.overlay.show_original)
        form.addRow("", self.show_orig)

        if cache_lines is not None and clear_cache is not None:
            row = QHBoxLayout()
            self.cache_label = QLabel()
            self.cache_btn = QPushButton("Clear", clicked=self._on_clear_cache)
            self.cache_btn.setToolTip("Forget saved translations; lines are translated again when they next appear")
            row.addWidget(self.cache_label, 1)
            row.addWidget(self.cache_btn)
            form.addRow("Translation cache", row)
            self._refresh_cache_label()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        note = QLabel("API keys are read from environment variables: DEEPL_AUTH_KEY, ANTHROPIC_API_KEY, "
                      "DEEPSEEK_API_KEY. Heuristics and hotkeys live in config.yaml.")
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addWidget(buttons)
        self._update_status(self.backend.currentText())
        self._numbers = (self.interval, self.font_size, self.opacity, self.cover_opacity)
        self._numbers_shown = [w.value() for w in self._numbers]

    def _refresh_cache_label(self) -> None:
        n = self._cache_lines()
        self.cache_label.setText(f"{n} saved translation{'s' if n != 1 else ''}")
        self.cache_btn.setEnabled(n > 0)

    def _on_clear_cache(self) -> None:
        self._clear_cache(self)
        self._refresh_cache_label()

    def _update_status(self, backend: str) -> None:
        try:
            t = self.cfg.translate
            probe = type(t)(**{**t.__dict__, "backend": backend})
            ok, why = create_translator(probe).available()
        except Exception as e:  # noqa: BLE001
            ok, why = False, str(e)
        text = ("OK" if ok else "Not available") + (f": {why}" if why else "")
        # word wrap only breaks at spaces: let a long path break after its separators too
        self.backend_status.setText(text.replace("\\", "\\\u200b").replace("/", "/\u200b"))
        self.backend_status.setStyleSheet("color: green" if ok else "color: #c00")

    def apply(self) -> dict[str, bool]:
        """Write values into the config (as state.json overrides). Returns what changed."""
        c = self.cfg
        changed = {"capture": False, "translator": False, "overlay": False}

        def put(key, value, group):
            if c.get(key) != value:
                c.set(key, value)
                changed[group] = True

        if self.monitor.currentIndex() != self._monitor_shown:  # only when picked here
            put("capture.monitor", self.monitor.currentIndex() + 1, "capture")
        # Only numbers that were changed here: one from config.yaml can be outside a field's range, or
        # finer than its steps, and what the field makes of it would be saved over it.
        interval, font_size, opacity, cover_opacity = (
            None if w.value() == was else round(w.value(), 2) for w, was in zip(self._numbers, self._numbers_shown))
        if interval is not None:
            put("capture.interval_s", interval, "capture")
        put("capture.method", self.method.currentData(), "capture")
        put("translate.backend", self.backend.currentText(), "translator")
        if self.local_gpu.isChecked() != (c.translate.local.gpu_layers > 0):
            put("translate.local.gpu_layers", 99 if self.local_gpu.isChecked() else 0, "translator")  # 99 = all layers
        put("translate.claude.model", self.claude_model.currentText().strip(), "translator")
        put("translate.deepseek.model", self.deepseek_model.currentText().strip(), "translator")
        put("translate.target_lang", self.target.currentText().strip(), "translator")
        if font_size is not None:
            put("overlay.font_size", font_size, "overlay")
        if opacity is not None:
            put("overlay.opacity", round(opacity / 100, 2), "overlay")
        if cover_opacity is not None:
            put("overlay.cover_opacity", round(cover_opacity / 100, 2), "overlay")
        put("overlay.transparent_bg", self.transparent.isChecked(), "overlay")
        put("overlay.show_original", self.show_orig.isChecked(), "overlay")
        return changed
