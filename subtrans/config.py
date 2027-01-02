"""Configuration: code defaults <- config.yaml (you edit) <- state.json (the app writes).

``config.yaml`` holds your tuned settings and comments; the app never rewrites it.
Things changed from the tray / settings dialog / hotkeys (overlay position, locked
region, translator choice, ...) are stored as overrides in ``state.json`` and
applied on top at startup. Delete state.json to go back to config.yaml values.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"
DEFAULT_STATE_PATH = ROOT / "state.json"


@dataclass
class CaptureCfg:
    source: str = "screen"  # screen | window | region
    monitor: int = 1  # from 1, in the order Windows lists them (the main one is mostly 1)
    method: str = "mss"  # mss = Windows GDI (~50-60 ms per 2256x1504 grab) | dxcam = DXGI desktop duplication (~9 ms)
    window_title: str = ""  # substring match, used when source == window
    region: list[int] | None = None  # [left, top, width, height] physical px, source == region
    interval_s: float = 0.4  # how often to grab + (maybe) OCR
    locked_interval_s: float = 0.2  # same, while locked to the subtitle band (OCR there takes ~60 ms)
    force_ocr_every_s: float = 2.0  # OCR at least this often even if nothing changed
    diff_mean_threshold: float = 1.0  # mean abs gray diff (0-255) that counts as "changed"
    diff_pixel_threshold: int = 25  # per-pixel diff that counts as a changed pixel
    diff_frac_threshold: float = 0.0005  # fraction of changed pixels that counts as "changed"


@dataclass
class OcrCfg:
    mode: str = "two_stage"  # two_stage | full
    det_limit_side_len: int = 1280  # detection on a copy downscaled to this long side (960 is faster but misses stylised text)
    rec_batch_num: int = 1  # boxes read per model call; 1 is fastest (a batch is padded to its widest box)
    # Once the video area is known, find text in it at (nearly) full size, and in the rest of the page
    # on a small copy only. Stylised captions shrunk with the whole screen can get lost.
    video_detect: bool = True
    page_detect_side: int = 640  # long side of the page copy (page text only matters for layout checks)
    det_limit_type: str = "max"  # max = downscale so the long side <= limit
    box_thresh: float = 0.5
    unclip_ratio: float = 1.6
    text_score: float = 0.5  # drop recognitions below this confidence
    max_rec_candidates: int = 8  # two_stage: recognize at most this many new boxes per tick
    always_recognize_top: int = 3  # the best N candidates are read first, before the rest
    debug_max_rec: int = 80  # in debug mode recognize up to this many
    threads: int = 0  # onnxruntime intra-op threads, 0 = library default
    use_directml: bool = False  # needs onnxruntime-directml instead of onnxruntime
    trim_mixed_lines: bool = True  # cut English danmaku read into a Chinese line off the text and its box


@dataclass
class HeuristicsCfg:
    position_reference: str = "auto"  # auto = relative to the detected video area; frame = whole capture
    preferred_y: float = 0.85  # vertical centre of subtitles as a fraction of the reference height
    vpos_sigma: float = 0.15  # width of the vertical preference
    center_tolerance: float = 0.25  # |cx - centre| / ref width at which "centred" reaches 0
    min_height_frac: float = 0.025  # typical subtitle line height range (fraction of ref height)
    max_height_frac: float = 0.11
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "center": 1.0,
            "vpos": 1.0,
            "position": 4.0,  # sqrt(center * vpos): centred AND low
            "inside": 1.0,
            "size": 1.0,
            "cjk": 1.0,
            "conf": 0.5,
            "changing": 1.5,
            "hysteresis": 0.75,
            "static": -3.0,
            "pattern": -5.0,
        }
    )
    min_score: float = 5.0  # best candidate must reach this to count as a subtitle
    confirm_new_boxes: bool = True  # a box must be seen twice (or replace the last subtitle) before it counts
    # Danmaku on screen? auto = detect it: with none seen for no_danmaku_after_s, a caption counts on
    # first sight (one scan sooner) | off = there is none: always count on first sight | on = always wait
    danmaku: str = "auto"
    no_danmaku_after_s: float = 20.0
    # ...and only when the reading is confident: a line still fading in is often misread
    # ("但那是废物" as "恒那是爱物", 0.76) and waits for a second look
    quick_min_conf: float = 0.85
    offcenter_captions: bool = True  # also accept big captions inside the video that aren't bottom-centre
    offcenter_min_score: float = 2.2  # size + cjk + 0.5*conf + 1.5*changing (+0.75 same spot as before)
    offcenter_min_height_frac: float = 0.035  # off-centre captions must be at least this tall (of video height)
    corner_max_height_frac: float = 0.07  # text smaller than this in the video's top corners = watermark/logo
    static_seconds: float = 8.0  # unchanged text at the same place this long = logo/watermark/UI
    danmaku_min_px_per_s: float = 40.0  # horizontal speed above which text is treated as danmaku
    track_ttl_s: float = 2.0  # forget a text box after this long unseen
    slot_window_s: float = 30.0  # window for counting how many different texts appeared at a spot
    merge_lines: bool = True  # merge stacked centred lines (two-line / bilingual subtitles)
    max_lines: int = 3
    max_captions: int = 3  # captions shown at once (e.g. one at the top and one at the bottom); 1 = only the best
    translate_only_cjk_lines: bool = True  # drop lines with no Chinese characters (e.g. the English half of bilingual subs)
    ignore_patterns: list[str] = field(
        default_factory=lambda: [
            r"^\d{1,2}:\d{2}(:\d{2})?(\s*/\s*\d{1,2}:\d{2}(:\d{2})?)?$",  # 12:34 / 45:00
            r"^[\d\s.,:/%万亿kKwW+-]+$",  # numbers, counts, 1.2万
            r"(?i)^(1080p|720p|480p|360p|4k|hdr).*",
        ]
    )


@dataclass
class SubtitleCfg:
    similarity_threshold: float = 85.0  # rapidfuzz ratio >= this = same subtitle (OCR jitter)
    stability_frames: int = 1  # require the same text this many OCR passes before translating
    clear_after_s: float = 1.2  # hide the overlay text after no subtitle for this long
    # A reading at the same spot as the current line, moments later, that shares at least this share
    # of its characters is a misread of the same line (danmaku crossing it), not a new line. 0 = off.
    same_spot_min_shared: float = 0.5


@dataclass
class ClaudeCfg:
    model: str = "claude-opus-5-5"  # claude-opus-5-5 | claude-sonnet-5-5 | claude-haiku-5-5 | claude-fable-5-2
    effort: str = "low"  # low | medium | high
    server_fallback: bool = True  # server-side refusal fallback (not available on Haiku)
    max_tokens: int = 4000
    timeout_s: float = 30.0


@dataclass
class DeepSeekCfg:
    model: str = "deepseek-flash"  # deepseek-flash (V4.1 Flash) | deepseek-v4-pro
    base_url: str = "https://api.deepseek.com"
    thinking: bool = False
    timeout_s: float = 20.0


@dataclass
class LocalCfg:
    """Offline translation with a small LLM run by llama.cpp's llama-server (CPU)."""

    server_exe: str = "models/llama.cpp-vulkan/llama-server.exe"  # relative to the project folder
    model: str = "models/qwen2.5-1.5b-instruct/qwen2.5-1.5b-instruct-q4_k_m.gguf"
    threads: int = 4  # CPU threads for the model; leave the rest to OCR
    gpu_layers: int = 0  # >0 offloads to the GPU via Vulkan (Settings checkbox sets 99 = all); slower than the CPU on a Radeon 840M
    context_size: int = 2048
    max_tokens: int = 64
    use_context: bool = False  # previous lines as context: made the 1.5B model slower and less reliable
    start_timeout_s: float = 60.0
    request_timeout_s: float = 15.0


@dataclass
class TranslateCfg:
    backend: str = "google"  # google | mymemory | local | deepl | claude | deepseek | none
    source_lang: str = "zh-CN"
    target_lang: str = "en"
    context_lines: int = 3  # previous subtitles sent as context to LLM translators
    cache_file: str = "translation_cache.json"
    cache_size: int = 5000
    claude: ClaudeCfg = field(default_factory=ClaudeCfg)
    deepseek: DeepSeekCfg = field(default_factory=DeepSeekCfg)
    local: LocalCfg = field(default_factory=LocalCfg)


@dataclass
class OverlayCfg:
    font_family: str = "Segoe UI"
    font_size: int = 28
    text_color: str = "#FFFFFF"
    outline_color: str = "#000000"
    bg_color: str = "#000000"
    opacity: float = 0.6  # background panel opacity (text stays opaque)
    max_width_frac: float = 0.7  # of the monitor width
    bottom_margin: int = 90  # logical px above the bottom of the monitor (default position)
    position: list[int] | None = None  # [x, y] logical px of the panel centre-bottom, set by move mode
    position_mode: str = "fixed"  # fixed = at `position` / bottom of screen | subtitle = over the original subtitle
    cover_opacity: float = 0.8  # background opacity in 'subtitle' mode (0.97 hides the Chinese fully; 0.8 lets the video show through)
    transparent_bg: bool = False  # no background box at all, just outlined text (both modes)
    follow_font_scale: float = 0.6  # 'subtitle' mode font size = original line height x this
    cover_margin: int = 4  # 'subtitle' mode: how far (logical px) the box reaches past the original line
    padding_x: int = 12  # space between the text and the edge of the box (logical px)
    padding_y: int = 6
    follow_min_font: int = 16
    follow_max_font: int = 72
    show_original: bool = False  # also show the recognised Chinese line in small text
    hide_from_capture: bool = True  # invisible to screenshots/recordings (and to our own OCR).
    # Set false if you want to record the screen WITH the translations; the overlay area is then
    # blacked out before OCR instead.
    debug_font_size: int = 11


@dataclass
class WindowCfg:
    show_on_start: bool = True  # open the control window at startup (False = start in the tray)
    always_on_top: bool = False
    position: list[int] | None = None  # [x, y] logical px, remembered when the window is hidden
    size: list[int] | None = None  # [width, height] logical px of the full form, remembered like the position
    compact: bool = False  # only the status, the captions and the main buttons ("Less" / "More")


@dataclass
class HotkeysCfg:
    toggle_run: str = "ctrl+alt+p"
    toggle_debug: str = "ctrl+alt+d"
    lock_region: str = "ctrl+alt+l"
    unlock_region: str = "ctrl+alt+u"
    toggle_overlay: str = "ctrl+alt+h"
    move_overlay: str = "ctrl+alt+m"
    quit: str = "ctrl+alt+q"


@dataclass
class LockCfg:
    min_samples: int = 5
    max_samples: int = 60
    pad_lines: float = 0.8  # vertical padding in multiples of the median line height
    widen_x: float = 1.3  # widen the observed subtitle span by this factor (if no video area known)
    locked_rect: list[int] | None = None  # [left, top, width, height]; set by the lock hotkey
    locked_relative_to_window: bool = False


@dataclass
class Config:
    capture: CaptureCfg = field(default_factory=CaptureCfg)
    ocr: OcrCfg = field(default_factory=OcrCfg)
    heuristics: HeuristicsCfg = field(default_factory=HeuristicsCfg)
    subtitle: SubtitleCfg = field(default_factory=SubtitleCfg)
    translate: TranslateCfg = field(default_factory=TranslateCfg)
    overlay: OverlayCfg = field(default_factory=OverlayCfg)
    window: WindowCfg = field(default_factory=WindowCfg)
    hotkeys: HotkeysCfg = field(default_factory=HotkeysCfg)
    lock: LockCfg = field(default_factory=LockCfg)
    log_level: str = "INFO"

    # not dataclass fields that get serialised:
    _state: dict = field(default_factory=dict, repr=False, compare=False)
    _state_path: Path | None = field(default=None, repr=False, compare=False)
    _saved_text: str | None = field(default=None, repr=False, compare=False)  # what state.json holds

    # ----------------------------------------------------------- overrides
    def set(self, dotted: str, value: Any) -> None:
        """Set a value and remember it as a state.json override."""
        obj = self
        parts = dotted.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        if not hasattr(obj, parts[-1]):
            raise KeyError(dotted)
        with _STATE_LOCK:  # the scanning thread saves the lock region too
            setattr(obj, parts[-1], value)
            node = self._state
            for p in parts[:-1]:
                child = node.get(p)
                if not isinstance(child, dict):
                    child = node[p] = {}
                node = child
            node[parts[-1]] = value

    def get(self, dotted: str) -> Any:
        obj: Any = self
        for p in dotted.split("."):
            obj = getattr(obj, p)
        return obj

    def save_state(self) -> None:
        """Write the overrides to state.json, if they changed. The UI thread and the scanning
        thread (lock / unlock) both save, so the whole write happens under the lock."""
        if self._state_path is None:
            return
        with _STATE_LOCK:
            text = json.dumps(self._state, indent=2, ensure_ascii=False)
            if text == self._saved_text:
                return
            try:
                write_atomic(self._state_path, text)
                self._saved_text = text
            except OSError as e:
                log.warning("could not save %s: %s", self._state_path, e)


_STATE_LOCK = threading.RLock()


def write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` with ``text``. Written to a temporary file first and swapped in, so a crash
    or power cut mid-write leaves the old file or the new one, never a truncated one."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _merge_into(obj: Any, data: dict, path: str = "") -> None:
    if not isinstance(data, dict):
        return
    names = {f.name: f for f in dataclasses.fields(obj)}
    for key, value in data.items():
        if key.startswith("_") or key not in names:
            log.warning("unknown config key: %s%s", path, key)
            continue
        cur = getattr(obj, key)
        if dataclasses.is_dataclass(cur):
            if isinstance(value, dict):
                _merge_into(cur, value, f"{path}{key}.")
            else:
                log.warning("ignoring config %s%s: expected a section, got %r", path, key, value)
        elif isinstance(cur, dict) and isinstance(value, dict):
            merged = dict(cur)
            merged.update(value)
            setattr(obj, key, merged)
        elif isinstance(cur, str) and isinstance(value, bool):
            # YAML reads a bare on / off (or yes / no) as true / false: "danmaku: off" means "off"
            setattr(obj, key, "on" if value else "off")
        else:
            setattr(obj, key, value)


def load_config(config_path: Path | str | None = None, state_path: Path | str | None = None,
                use_state: bool = True) -> Config:
    cfg = Config()
    cpath = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if cpath.exists():
        data = yaml.safe_load(cpath.read_text(encoding="utf-8")) or {}
        _merge_into(cfg, data)
    else:
        log.info("no %s, using built-in defaults", cpath)
    spath = Path(state_path) if state_path else DEFAULT_STATE_PATH
    # without the saved settings nothing is saved either: only this run's changes would replace them
    cfg._state_path = spath if use_state else None
    if use_state and spath.exists():
        try:
            state = json.loads(spath.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                raise ValueError(f"expected an object, got {type(state).__name__}")
            cfg._state = copy.deepcopy(state)
            _merge_into(cfg, state)
        except (OSError, ValueError) as e:
            log.warning("ignoring unreadable %s: %s", spath, e)
    return cfg
