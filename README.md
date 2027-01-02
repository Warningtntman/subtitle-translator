# Subtitle Translator

Translates burnt-in Chinese subtitles from whatever video is playing on your screen (built with Bilibili in mind) and shows the English in a small always-on-top overlay.

It screenshots the screen a few times a second and runs OCR on everything it sees. It then scores each piece of text to decide which one is the subtitle and which is danmaku, watermarks or page UI. Only when the subtitle changes does it translate.

Everything runs locally on the CPU except the translation call, and with the offline translator nothing leaves your PC at all. The OCR models (PP-OCRv6 via RapidOCR) ship inside the pip package, about 30 MB, so nothing else gets downloaded.

It runs on Windows only: the overlay, hotkeys, screen capture and tray icon use Win32 calls.

## Setup (Windows 10 2004+ / Windows 11)

You need Python 3.10 to 3.13. RapidOCR doesn't support 3.14 yet. In PowerShell:

```powershell
git clone https://github.com/Warningtntman/subtitle-translator.git
cd subtitle-translator
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File scripts\create_shortcuts.ps1
```

The last line puts a "Subtitle Translator" shortcut with the 字 icon on your Desktop and in the Start menu, so you can also type "Subtitle" into Start. Rerun it if you move the project folder, and delete the two shortcuts to remove them.

For the offline translator (optional, 1.2 GB), also run:

```powershell
.venv\Scripts\python.exe scripts\get_local_model.py
```

It downloads the Qwen2.5-1.5B model from Hugging Face and llama.cpp from GitHub into `models\`, checks their SHA-256 hashes, and skips anything already there. Add `hy-mt2` for Tencent's Hy-MT2-1.8B translation model instead (1.1 GB), `index` for Bilibili's Index-Translate-2B (1.3 GB), or `all` for all three; see [The local translator](#the-local-translator).

## Starting it

Use whichever is handiest. None of the first three opens a terminal window.

- The **Subtitle Translator** shortcut on the Desktop or in the Start menu.
- **Start Subtitle Translator.bat** in the project folder.
- Pin either shortcut to the taskbar.
- From a terminal, `.venv\Scripts\python.exe run.py`. Plain `python run.py` works too: if that Python lacks the packages, it hands over to the project's `.venv` by itself.

The control window opens and the tool starts scanning the whole primary screen. Play a video with Chinese subtitles and the translation shows up just above the bottom of the screen.

Starting the app a second time doesn't run a second copy; it just brings the running one's window to the front. Add `--tray` to start without the window. If it can't start, you get a message box explaining why, and the details go to `startup_error.log`.

To try it without a real video, open `scripts\fake_player.html` in a browser. It's a Bilibili-style page with timed subtitles, scrolling danmaku and a watermark.

## Control window

The window shows:

- the status line: what the app is doing, the time per scan, how many texts are on the screen and what's being captured. The dot is green only while it is really scanning; amber means it is waiting, for example for a window that is closed or minimised.
- every Chinese line on the screen with its translation, which translator produced it and how long it took ("cached" for repeats). Lines that have ended stay there, dimmed. **Copy** copies both languages.
- buttons for pause, show all text, lock, unlock, overlay on/off and move overlay
- dropdowns for the capture source (whole screen, a window, a dragged region), the translator and its model, and where the overlay goes
- Settings..., a "Stay on top" checkbox, Hide to tray and Quit

**Less** at the top right leaves only the captions and the main buttons, which makes the window about half as high; **More** brings the rest back. The window's size, place and form are remembered. Hold the mouse over a button to see what it does.

Closing the window hides it; the app keeps running. Click the 字 tray icon to bring it back. On Windows 11 new tray icons start out in the overflow area behind the ^ next to the clock, so drag the icon onto the taskbar if you want it in view. Messages such as "can't lock yet" appear at the bottom of the window, or as a tray notification while the window is hidden or minimised. The answer to a hotkey also shows for a few seconds near the top of the screen, over a fullscreen video too. Something that stays wrong, such as a translator without its key, stays there in amber until it's dealt with.

Like the overlays, the window is hidden from screen capture. You can put it over the video and the OCR still reads what's underneath. Screen sharing and recordings won't show it either.

## Where the translation appears

The Overlay dropdown (also in the tray menu, or `overlay.position_mode` in `config.yaml`) has two settings:

- **Bottom of the screen** (`fixed`, the default). A box just above the bottom of the screen. Drag it elsewhere with Move overlay.
- **On the subtitle** (`subtitle`). The English is placed right on top of the Chinese subtitle, centred on it and at least as big, with a partly see-through background (`cover_opacity: 0.8`): the video shows through faintly while the English stays readable. Set it to 0.97 to hide the Chinese completely. The font size follows the original line height (`follow_font_scale`), and the box moves whenever the subtitle does, for example between one and two lines.

The box size in subtitle mode comes from `follow_font_scale` (English font size = original line height × this, 0.6), `padding_x` / `padding_y` (12 / 6 px inside the box) and `cover_margin` (4 px past the original line). It is never smaller than the original line, so the Chinese stays covered.

**Transparent background** (checkbox next to the Overlay dropdown, tray menu, Settings, or `overlay.transparent_bg`) drops the box and draws only the text with a thicker black outline. Settings also has a background opacity slider for each mode, if you want the box see-through rather than gone. In subtitle mode, the English then goes just above the Chinese line instead of over it (beside it, for a vertical column).

Several captions can be on screen at once, for example a line at the top of the frame and a subtitle at the bottom, or two speech bubbles. Each one is translated on its own (up to `heuristics.max_captions`, default 3; set it to 1 for only the best one). On the subtitle, each gets its own box over it; where two would overlap, they share the room between them or move apart a little. At the bottom of the screen, they're stacked in the one box, top caption first.

In subtitle mode the overlay hides as soon as a new line appears and comes back when that line's translation is ready, so you never see the previous line's English over a new Chinese line. With a slow translator you'll briefly see the Chinese between lines. If OCR only reads the same line better, its translation stays up until the better one is ready. Where a translation failed, the box shows the Chinese with "translation failed" under it. This mode needs `hide_from_capture: true`; otherwise the OCR would read the English sitting on top of the Chinese.

## Version

The version shows in the control window's title bar and the tray tooltip, and `python run.py --version` prints it. What changed in each version is in [CHANGELOG.md](CHANGELOG.md). If a newer version is saved while the app is running, the control window tells you to restart it.

## Hotkeys

| Keys | Action |
|---|---|
| Ctrl+Alt+P | Pause / resume |
| Ctrl+Alt+D | Show all text (debug view) |
| Ctrl+Alt+L | Lock the scan region to where subtitles have been appearing |
| Ctrl+Alt+U | Unlock (scan the whole source again) |
| Ctrl+Alt+H | Show / hide the overlay |
| Ctrl+Alt+M | Move the overlay (drag it, press again to save) |
| Ctrl+Alt+Q | Quit |

Change them under `hotkeys:` in `config.yaml`. If one doesn't work, the control window (or the tray, without the window) says which and why: another program uses it, the key doesn't exist, or it's set twice.

Right-clicking the tray icon gives the same actions as the control window. Settings... opens a dialog for monitor, OCR interval, translator, models, target language, the two font sizes and opacity. You can leave it open while you use the rest.

## Typical workflow

1. Start the tool and play the video. Fullscreen works best, but a normal browser window is fine.
2. Press Ctrl+Alt+D. Every detected text gets a box labelled with its OCR text and score: green is the chosen subtitle, red is danmaku, grey is static text, orange is ignored patterns like timestamps. A cyan dotted box marks the area the tool thinks is the video. A magenta dashed box previews the lock region.
3. After a few subtitles have gone by, press Ctrl+Alt+L. From then on only that band gets scanned. In testing that cut a scan from about 360 ms to about 60 ms, so the tool also scans twice as often (`capture.locked_interval_s: 0.2`) and spots new lines sooner. Page text can't be mistaken for a subtitle anymore either.
4. Press Ctrl+Alt+U to go back to whole-screen scanning, for example after switching to a different video layout.

The lock is saved, so it survives restarts until you unlock.

## Translators

| Backend | Key | Notes |
|---|---|---|
| `google` (default) | none | Free Google web endpoint, the one deep-translator used. It's unofficial and can stop working at any time. Google sometimes answers a network with a CAPTCHA page, as it did on the network used for testing. The tool spots that from the redirect in about 0.3 s and uses MyMemory for 10 minutes, doubling the wait up to an hour each time Google refuses again. |
| `mymemory` | none | Free MyMemory API, about 5000 characters a day anonymously. 0.6 to 0.9 s per line in testing once the connection is warm. |
| `local` | none | Offline. Qwen2.5-1.5B-Instruct (or the translation models Hy-MT2-1.8B and Index-Translate-2B, for better translations) run by llama.cpp on the CPU (`scripts\get_local_model.py` fetches it). 0.4 to 0.6 s per line while OCR runs, about 0.25 s on an idle machine. No quota and no internet needed. Best of the free options on internet slang ("这波操作666" becomes "This is awesome!"), but as a small model it occasionally gets who-did-what wrong. |
| `deepl` | `DEEPL_AUTH_KEY` | Previous subtitle lines go along as DeepL's `context`. |
| `claude` | `ANTHROPIC_API_KEY` | Pick the model in the tray: `claude-opus-5-5` (default), `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-fable-5-2`. Runs at `effort: low` for speed. Haiku is the fastest and cheapest if latency matters more than nuance. |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-flash` (DeepSeek-V4.1-Flash, default) or `deepseek-v4-pro`. Thinking mode is off for speed. |
| `none` | none | Shows the recognised Chinese without translating. Useful for checking OCR. |

To set a key permanently, run this once and then open a new terminal:

```powershell
setx ANTHROPIC_API_KEY "sk-ant-..."
```

The LLM translators get the last 3 subtitles as context. The prompt tells them the text came from OCR and may contain mistakes. For Opus, Sonnet and Fable the Claude backend turns on Anthropic's server-side refusal fallback, so a declined line gets retried on a fallback model instead of coming back empty. Turn that off with `translate.claude.server_fallback: false`.

Translations are cached in `translation_cache.json`, so a repeated line costs nothing.

### Speed

From a caption appearing to its translation on screen, the delay is one capture-and-scan plus the translation, plus a second capture-and-scan when the caption is somewhere new (it has to be seen twice). Measured on a Ryzen AI 5 340 laptop with a 2256x1504 screen and the local translator:

| Step | Typical time |
|---|---|
| Waiting for the next screenshot (scans run back to back) | 0–0.62 s |
| Screen capture | 0.05 s (0.01 s with fast capture) |
| Text detection (player area, plus the page on a small copy) | 0.35 s |
| Reading up to 8 boxes | 0.20 s |
| Everything else in a scan (change check, tracking, scoring) | 0.02 s |
| Translation (local; repeated lines come from the cache) | 0.34 s |
| Drawing the overlay | 0.01 s |

That adds up to about 1.0–1.6 s for the next line in the same place and 1.3–1.9 s for a caption in a new place, where the translation runs during the confirming scan. A scan took 0.67 s before each box was read on its own (a batch is padded to its widest box; several boxes are now read side by side, four at a time, or two while the local model shares the CPU) and box matching was vectorised, and the capture took 20 ms longer before its colour conversion moved to OpenCV. Most of what's left of the capture is the Windows screen grab itself. The 0.1–0.4 s scan interval only matters when a scan is faster than that.

Finding text on a smaller copy of the screen (`ocr.det_limit_side_len: 960`) saves another 0.15 s per scan, but on the danmaku recording it showed one stylised caption 2 s late and missed the first line of another, so 1280 is the default.

What the tool does to keep the delay down:

- It reuses one HTTPS connection per translator thread instead of opening a new one per line. For MyMemory that took a line from about 1.7 s to 0.6 to 0.9 s.
- Up to 3 requests run at once, so a slow reply never holds up the next subtitle. Late replies for lines that are already gone are cached but not shown.
- Translation starts as soon as a likely line is first seen, off-centre captions included, while the tool is still waiting for the second sighting that confirms it. When the confirmation arrives, the translation is often already cached.
- While locked, it scans every 0.2 s instead of 0.4 s.

### Translation cache

Every translation is saved in `translation_cache.json` (up to `translate.cache_size`, 5000 lines), separately for each translator and model, so a line that comes up again is shown instantly. To start over, use **Clear** next to "Translation cache" in Settings, or **Clear translation cache...** in the tray menu. Deleting the file by hand only works while the app is closed, because the app writes the cache back when it quits.

### The local translator

Pick "Local (offline)" in the Translator dropdown, and the model in the dropdown next to it (also in the tray menu under Translator > Local model). Three models are supported:

| Model | Median per line, idle | With OCR running | |
|---|---|---|---|
| Qwen2.5 1.5B (default) | 0.39 s | 0.49 s | fastest |
| Hy-MT2 1.8B (Tencent, Apache-2.0) | 0.55 s | 0.63 s | a translation model: better translations |
| Index-Translate 2B (Bilibili, Apache-2.0) | 0.82 s | 1.30 s | a translation model: best translations, slowest |

All three were run on the 167 different captions from the five test recordings. Hy-MT2 got the meaning right on clearly more of them: better on about 45, worse on about 10, the same on the rest. "你好，有人吗？ 两份炒饭谢谢！" came out as "Hello, is anyone there? Two servings of fried rice, thank you!", where Qwen wrote "Thank you for the fried rice". It keeps the brackets around inner thoughts and writes names as pinyin ("Huang", "Hai Mo") instead of inventing English ones. Qwen is better on lines the OCR misread, because its prompt tells it to expect mistakes: Hy-MT2 translates "香茄汤" (meant: 番茄汤, tomato soup) as "cigar tea". Telling Hy-MT2 the text came from OCR didn't fix that, and giving it the previous lines made it slower and twice made it translate those lines too, so it gets Tencent's own prompt and the line alone. Get it with `scripts\get_local_model.py hy-mt2`.

Index-Translate-2B, from Bilibili's own team, translated best: better than Hy-MT2 on about 60 lines and worse on about 4. Its English reads naturally ("Big Cat, you've crossed the line!"), it knows Arknights names and terms (Kal'tsit, Skadi, Aegir, Rhodes Island, Originium Arts, "operators") and internet slang: "博士你别似了啊", with 似 standing in for 死, became "Doctor, don't die!", which the other two missed. It still sometimes gets a name slightly wrong ("Alerine" for Irene) and reads "香茄汤" literally too. It's built on Qwen3.5 with a much larger vocabulary, which makes it the slowest: a caption appears about 0.8 s later than with Qwen, which matters for short lines. It gets its subtitle prompt format, told that the text is OCR'd video subtitles (that read misrecognised lines a little better than its plain prompt, at the same speed), with its thinking mode switched off. Get it with `scripts\get_local_model.py index`.

Every line was also graded 0-3 against careful reference translations (3 = right and natural, 0 = wrong):

| Model | Average | Lines graded 3 | On lines the OCR misread or cut short |
|---|---|---|---|
| Qwen2.5 1.5B | 1.90 | 48 of 167 | 1.23 |
| Hy-MT2 1.8B | 2.18 | 65 | 1.42 |
| Index-Translate 2B | 2.56 | 113 | 1.87 |

Before the local model translates a line, a few OCR misreadings that are safe to fix without a model are fixed (`subtrans\ocrfix.py`): a dash or trailing dots read as 一 ("兄弟一", which the models translate as "Brother one"), 呜 read as 鸣, 今 read as 令 at the start of a phrase ("令日的胜负", which Index-Translate turned into "Victory or defeat tomorrow"), a doubled stutter syllable ("难难道说"). A line that is only an exclamation ("嗯……", "呜呜呜") is translated from a table ("Mm...", "Waaah") rather than by the model, which turned those into "Okay" or "Wheeee". Together with the surer-reading rule (see [How it picks the subtitle](#how-it-picks-the-subtitle)) this lifted the misread and partial lines' grade to about 1.75 / 1.94 / 2.26, without making any clean line worse. Asking the model to correct the Chinese first, offering it the OCR's second-choice characters, or telling Hy-MT2 to expect typos were tried and didn't help.

To rerun the comparison, for example after a new model comes out, use `.venv\Scripts\python.exe scripts\eval_translators.py` (or name models: `qwen`, `hy-mt2`, `index`, or a `.gguf` path). It translates the 167 captions in `tests\data\translation_refs.json` through the app's own translator and prints the time per line and a chrF score against the references (0-100). chrF is rough: it ranks Index-Translate clearly first (54 against about 40) but can't tell Qwen and Hy-MT2 apart, which the grades do.

Saved translations are kept separately per model.

The app starts llama.cpp's `llama-server` in the background on a private localhost port. That takes 1 to 2 seconds and happens as soon as you pick it, not at the first subtitle. The model uses about 1.5 GB of RAM while this translator is selected. It stops when you switch to another translator or quit, and Windows kills it too if the app crashes or is force-closed.

An earlier benchmark on the same laptop (Ryzen AI 5 340) against the alternatives, on a different set of lines, median time per line:

| | Idle | OCR on whole screen | OCR locked to subtitles |
|---|---|---|---|
| MyMemory (online) | 750 ms | 510 ms | not run; it uses the network, not the CPU |
| Local Qwen2.5-1.5B, CPU | 250 ms | 490 ms | 390 ms |
| Qwen on the Radeon 840M (Vulkan) | 450 ms | 640 ms | 560 ms |
| NLLB-200 600M (CTranslate2) | 300 ms | 420 ms | 380 ms |

The integrated GPU was slower than the CPU, so `local.gpu_layers` stays 0 by default. NLLB was about as fast but made real mistakes, so it isn't wired in.

A dedicated graphics card is a different story. On a desktop with an RTX 3060 Ti (8 GB) and a Ryzen 7 3800X, all 167 test captions, with the app scanning the screen alongside (`scripts\eval_translators.py --gpu-layers 99`), median time per line:

| Model | CPU (4 threads) | GPU (all layers, Vulkan) |
|---|---|---|
| Qwen2.5 1.5B | 0.47 s | 0.06 s |
| Hy-MT2 1.8B | 0.67 s | 0.08 s |
| Index-Translate 2B | 0.80 s | 0.12 s |

The translations are as good (chrF within a point either way); 77–89% of lines come out word for word the same, and the rest differ the way two runs of slightly different arithmetic do. On such a card Index-Translate, the best of the three, is faster than Qwen on the CPU. Turn it on with **Run the local model on the GPU** in Settings, which saves `local.gpu_layers: 99` in `state.json`, so it applies to that PC only and a laptop sharing the project stays on the CPU. The bundled llama.cpp build uses Vulkan, which works on NVIDIA, AMD and Intel graphics.

On the GPU the model takes one line at a time (`--parallel 1`): when several captions come in together, the second waits about 0.1 s for the first. Letting llama.cpp batch them together was no faster, and its Vulkan backend compiles the GPU code for each batch size the first time that size comes up. Index-Translate stalled 11–14 s the first time 3 lines arrived at once and 8 s the first time 4 did, in the middle of a video. NVIDIA's driver then keeps the compiled code on disk until the next driver update. One line at a time only ever needs code for one line. The start-up warm-up also processes pieces of every size from 1 to 8 tokens and a spread up to 256, because after the first line only the end of each prompt is processed (the start is reused), in pieces of 5–28 tokens for Qwen's test captions and 1–8 for half of Hy-MT2's, and each size from 1 to 8 needs its own GPU code. That takes a few seconds in the background at start-up on a laptop GPU.

On the CPU, OCR and the model share it. When `local` is the translator and runs on the CPU, OCR uses 4 threads (`ocr.threads`) and the model uses 4 (`local.threads`); that split measured best. OCR's threads sleep while they wait for work instead of spinning on a core, onnxruntime's default. On the danmaku recording with Qwen translating alongside, that took the app from about 50% to about 37.5% of all 12 CPU threads and made translations about 20% faster, at the same scan speed. With spinning off, 6 OCR threads scanned about 10% faster for about 45% CPU. llama.cpp's own polling (`--poll`) made no difference, so it's left at its default. The model is started with `--device none`, because the Vulkan build otherwise uses the graphics chip a little even with no layers on it, which made a line 4–17% slower. With the model on the GPU, OCR gets onnxruntime's default thread count instead of 4. Switching the GPU checkbox, or switching to or from the local translator, while the app runs rebuilds OCR with the new count, a pause of about a second.

Previous lines are not sent as context (`local.use_context: false`, and never to Hy-MT2). With context the 1.5B model got slower and less reliable, and once it returned the Chinese untranslated. If a reply comes back in Chinese anyway, the tool asks once more with a stricter prompt. A single Chinese character left in an otherwise translated line is dropped.

The biggest remaining factor is the translator itself. Where Google's free endpoint is blocked, as it was during testing, the free options are MyMemory at under a second or the local model at about half a second. DeepL (the free API plan needs a key), DeepSeek Flash and Claude Haiku are the fast keyed options; they haven't been timed yet because no keys were set during testing.

## How it picks the subtitle

Every scan does four things:

1. Grab the screen with mss (about 35 ms for 2256x1504) and compare a tiny grayscale copy with the last OCR'd frame. Where captions appear (the bottom 40% of the video and a strip through each caption on screen) is also compared at full size, because a short line of small captions changing on a still scene (你好 → 再见) changes too few pixels of the tiny copy. If nothing changed, OCR is skipped, apart from a check every 2 s, and a picture that is exactly the same (a paused video) isn't searched again even then.
2. Find the text boxes, then read only the ones most likely to be subtitles. Once the video area is known, the player area is searched on its own at near full size (91% on a 2256x1504 screen, against 57% for the whole screen), because stylised captions can get lost on a shrunk copy, and the rest of the page is searched on a small copy (`ocr.video_detect`, `ocr.page_detect_side`). When the player is as wide as the screen (fullscreen, even with letterbox bars), that crop would be searched at the same scale as the whole screen, so the whole screen is searched in one pass instead (280 ms against 347 ms on a 2256x1504 frame). The video area is an estimate and can be too small during a still scene, so a line crossing the edge of the searched area is completed from the page search. Unread boxes inside the video area always go first, so page text around the player can't crowd out a caption. Boxes whose pixels haven't changed reuse their earlier text, so steady page text gets read once, and the page around the player is searched again only when something changed there. In debug mode everything is read.
3. Track boxes across scans and give each one a score. All weights live under `heuristics:` in `config.yaml`:
   - `position`: centred and near `preferred_y` (85% of the way down), relative to the detected video area. The tool finds that area from where the screen keeps moving, so a non-fullscreen player left of centre still counts as centred. A pixel has to change on several scans to count, so a window popping up doesn't register as video, and the estimate only moves to a new area after it has held for several scans. Animations often hold still images for seconds, which that never picks up, so scene cuts are used too: a cut changes the whole player at once while the page around it stays still, and two cuts that agree on the same rectangle set the video area right away. (A cut back to the picture before it counts less: that is what closing a menu looks like.) When most of the screen around that rectangle changes three times, as after going fullscreen, the area is worked out afresh. While the screen is still, it stays as it was.
   - `changing`: the spot has shown several different texts recently, which is what subtitles do.
   - `static` (penalty): the same text has sat in the same place for more than `static_seconds`. That catches logos, watermarks, channel names and nav bars.
   - `pattern` (penalty): timestamps, view counts, `1080P` and similar.
   - Danmaku is excluded outright. It's recognised by how it moves: right to left, faster than `danmaku_min_px_per_s` and by at least half its height per scan, with both ends of the box moving together and the same width each time, because it's the same text. While it is still coming in at the right edge of the video, its left end moving on is enough. A subtitle whose detected box wobbles, whose text shakes or zooms, or whose box grows or shrinks at one end fails those tests and isn't mistaken for danmaku.
   - Danmaku crossing a caption. The text detector often reports the caption and the danmaku over it as one box, so the reading mixes English danmaku words into the Chinese line ("(哈基煌，你已经输yhy!arewe playing mind"). The English words are dropped, and the box is narrowed to where the Chinese characters are, using the character positions the recogniser reports (`ocr.trim_mixed_lines`). Short all-caps words inside a Chinese line, like "PRTS" or "OK", are kept. An English line with a single Chinese character in it is dropped.
   - Small text in the video's top corners is a watermark, channel logo or player button, and never a subtitle (`corner_max_height_frac`). Text seen there that way is remembered, so the watermark still doesn't count when danmaku passing through it makes its box as tall as a caption.
   - Text memory. The tool remembers the content of text that stayed static (page UI, watermarks) or scrolled (danmaku). Sometimes the OCR merges two lines, or reads half of a title because a window covers the rest. If most of the result's characters match one remembered text, the box is excluded. A line at an established subtitle spot (three or more different lines seen there) is exempt, because viewers often quote the subtitle in danmaku.
   - A brand-new box has to show up on two scans before it can win, unless it replaces the previous subtitle in the same spot. That stops a danmaku line from winning on first sight. Without danmaku that wait isn't needed, and skipping it shows captions about one scan sooner. The **Danmaku** setting (control window, tray menu, or `heuristics.danmaku`) chooses: **Auto-detect** skips the wait once no danmaku has been seen for 20 seconds (`no_danmaku_after_s`) and goes back to waiting when it appears; danmaku means text that keeps sliding left (3 slides within 15 seconds), so a one-off, like a watermark whose box changes shape, doesn't count. **Off** never waits, **On** always waits. Even then a line still fading in waits a scan: one caught in pieces, or one the recogniser is unsure of (under `quick_min_conf`, 0.85), since a half-drawn line is often misread.
   - Stacked lines (two-line or bilingual subs) merge when they're centred on each other or share a left edge. So do pieces of one line that the detector split apart, for example where the player's progress bar crosses the subtitle while the mouse is over the video. Lines without Chinese are dropped before translation; set `translate_only_cjk_lines: false` to keep them.
   - Off-centre captions. Animations often put a line next to the speaker or at the top of the frame instead of bottom-centre. Big Chinese text inside the video area is accepted (`offcenter_captions`) once it has been seen on two scans. Vertical captions, a column of characters as on some end cards, count too: a box at least 1.5 times taller than wide is read rotated and its character size is its width, pieces of the column that the text detector cut off (often the first character) are joined back on, and two columns are listed right to left.
   - Several captions. After the best one, other text that qualifies on its own (a normal subtitle score, or the off-centre rule) becomes another caption, up to `max_captions`. It has to be inside the video area and not overlap a caption already picked, and only once the video area is known. Each caption keeps its own current line, so a top caption and a bottom subtitle change and clear independently. A piece of a caption that's already showing never becomes a caption of its own.
   - When most of the on-screen text moves at once (you switched windows or scrolled), the tool forgets positions and the video area and starts over. Text memory is kept. Fast danmaku also leaves most boxes somewhere new on every scan, so the text that stood still on earlier scans has to be gone too; in a fullscreen video with heavy danmaku and little else on screen, the tool used to start over on every scan and never confirm a subtitle. It remembers the layout it left, so switching back to the video page brings the video area back at once.
4. Compare each caption with the line currently shown for it using a fuzzy match (`rapidfuzz`, threshold 85). One misread character doesn't trigger a new translation, and neither does a reading of only part of the current line, such as half of it hidden behind the player controls. With danmaku crossing a caption, each scan can read it a little differently. A reading at the same spot moments later that shares most of its characters with the current line counts as a misread of it, not a new line (`subtitle.same_spot_min_shared`). When the OCR is sure of both, though (0.9 or more for every character), and Chinese characters differ, it is a new line once a second look reads it the same (是吗 → 是的). A longer reading, where more of the line has appeared, is still treated as new, and within 2 seconds of a line being shown, a reading with all of it plus a few more characters replaces it (the line was caught still appearing). So does a reading with the same number of characters that the OCR is clearly surer of: a caption caught while animating in often has a character misread with low confidence ("溥士人呢", 0.58), and the next scan reads it right ("博士人呢", 0.99).

### Tested on a real video

On a Bilibili animation with bracketed subtitles at the bottom plus stylised captions placed beside characters and at the top of the frame, two screen recordings (about 2½ minutes of video) were replayed through the engine. A reference list was built by running full OCR on the player area every 2nd frame. The tool picked all 25 captions in the main recording, each within 0.4 s of it appearing, with no wrong picks. That includes the stretch where the Claude window was in front and the moment of switching back to the browser.

A third recording of the same video, 3⅓ minutes with danmaku on, puts heavy English danmaku (bilibili.com/en) across the captions, many of which sit in the top half of the frame. All 46 captions were picked, each within 0.4 s of appearing. No English words were left in any pick and nothing else was picked by mistake. About a fifth of them come through partly garbled, where danmaku covered the characters themselves. A caption whose text keeps changing as danmaku crosses it is usually translated once; a few were translated two or three times. Played live in the app with the local translator, the whole video's captions came through, with translations taking 0.2–1.1 s (most 0.3–0.6 s).

A second video from the same channel is harder: almost every caption is stylised and placed off-centre, often at the top left, in several colours, with long stretches of still images and black title cards. In a 4-minute recording that started mid-video and included a switch to another window and back, 53 of 55 captions were picked, with nothing picked by mistake. The two misses were already gone before the replay had seen enough of the video to locate the player, which is a side effect of starting the replay mid-video; the app, running from the start, caught them live. Before scene cuts were used to find the video area, the first 22 seconds of that recording produced nothing.

A third video, recorded while the app ran live without danmaku, had two captions on screen at once in several places. One of them, a dark-blue "嗯？" beside "你好，有人吗？", was missed because text detection on the whole screen shrunk to 57% lost it. Searching the player area on its own at near full size finds it. Replaying all five recordings with that change, every caption found before was still found, plus "嗯？" and "兄弟—", and many lines read more fully, such as "(哈基煌，你已经输了！" instead of "(哈基煌，你已经输". Where heavy danmaku crosses the captions, some readings came out cleaner and some more garbled. New mistakes are brief: a leftover of a line as it faded out ("参你耶，海沫！") and a "博士" read off a thumbnail on the player's end screen after the video finished.

The recordings themselves aren't in the repository. `scripts/demo_ocr.py --live N` runs the same kind of check on whatever is on your screen.

To see the scores for whatever is on your screen right now, run:

```powershell
python scripts\demo_ocr.py --live 20          # 20 scans of the screen, then a score table + annotated PNG in demo_out\
python scripts\demo_ocr.py --image shot.png   # one screenshot
python scripts\demo_ocr.py                    # the synthetic Bilibili frames
```

## Files

| File | What it is |
|---|---|
| `config.yaml` | Your settings, with comments. The app never writes to it. |
| `state.json` | Changes you make from the control window, tray, settings or hotkeys (overlay and window position, lock region, translator). These override `config.yaml`. Delete it to reset. |
| `translation_cache.json` | Cached translations. |
| `models\` | The offline translator's files: llama.cpp and the models (1.1-1.3 GB each). Delete a model's folder to remove it, or the whole folder to remove everything. |
| `subtrans.log` | Log, including every subtitle and translation. |

`state.json` and `translation_cache.json` are saved by writing a temporary file and swapping it in, so a crash during a save leaves the old file, never half of one. None of the files the app writes are tracked by git.

## Fast capture (optional)

Settings → Capture method → **Fast (DXGI, dxcam)**, or `capture.method: dxcam` in `config.yaml`, grabs the screen with DXGI desktop duplication instead of the standard Windows (GDI) capture. On a 2256x1504 screen that takes about 9 ms instead of 55–70 ms, so every scan finishes about 50 ms sooner. The `dxcam` package (0.3.0, about 2 MB installed with `comtypes`) comes with `requirements.txt`.

It falls back to standard capture for anything it can't grab, such as a region spanning two displays. If it fails three times in a row (for example on the Windows secure desktop, or with some virtual displays), the app shows a message and stays on standard capture until you restart. The tool always grabs whole displays through dxcam and cuts out the area itself, and never releases a dxcam camera before exiting, because changing a dxcam camera's region or releasing it crashes Python with dxcam 0.3.0.

## Optional GPU (DirectML)

DirectML runs the OCR on any DirectX 12 GPU (AMD, Intel or NVIDIA), with no CUDA needed:

```powershell
pip uninstall -y onnxruntime
pip install -r requirements-directml.txt
```

Then set `ocr.use_directml: true`. Measure before keeping it. RapidOCR's docs say the GPU can be slower than the CPU for OCR because every frame has a different number and size of text boxes.

## Troubleshooting

- **Hotkeys say they're "already used by another program".** Usually that's an older copy of this app still running, for example one started from a terminal before the single-instance check existed. Quit it and start again.
- **The overlay doesn't show in screenshots or screen recordings.** That's on purpose. The overlay, debug view and control window are hidden from capture so the tool never reads its own text. To record the screen with the translations visible, set `overlay.hide_from_capture: false`. The tool then blacks out the overlay area before OCR instead.
- **Danmaku gets picked.** Moving danmaku is filtered, and English danmaku crossing a caption is cut out of it. Bilibili's top/bottom fixed danmaku is different: it sits still and centred and looks a lot like a subtitle (not yet tested on a real video). Turn on Bilibili's "防挡字幕" (keep danmaku off subtitles) option or hide fixed danmaku. Locking the region (Ctrl+Alt+L) also helps a lot.
- **Nothing gets picked, or the wrong line does.** Open the debug view and look at the scores. If the cyan video box is wrong, set `heuristics.position_reference: frame`. If subtitles sit unusually high, lower `preferred_y`. Raising `min_score` makes it pickier.
- **The video area captures as black.** Some DRM-protected players block screen capture. Bilibili normally doesn't. If it happens, turn off hardware acceleration in the browser.
- **Different scaling per monitor.** Debug boxes are mapped per screen, but mixed-DPI multi-monitor setups haven't been tested.
- **Lag between a subtitle appearing and the translation.** It's up to one scan (0.4 s, or 0.2 s while locked) plus the translator round trip. MyMemory took 0.6 to 0.9 s per line in testing; the first line after starting takes longer while the connection warms up. Cached lines are instant. See the Speed section above for faster options.

## Tests

```powershell
python -m pytest
```

That runs 381 tests. The logic tests cover dedupe, scoring, tracking, text memory, region locking, video-area stability, config layering, overlay placement, and the translation service (parallel requests, early translation, the Google-to-MyMemory fallback) and the local translator, including a real translation with the model when it's downloaded. The OCR tests run the real model over generated frames with a changing subtitle, scrolling danmaku and a static watermark. They check that each subtitle is emitted exactly once, that danmaku is never chosen, and that a window popping up over the page never turns half-hidden page text into a subtitle.

## Layout

```
Start Subtitle Translator.bat   double-click launcher (no terminal)
run.py                  entry point (python run.py [--tray] [--debug-view] [--translator X] [--selftest N])
assets/icon.ico         app icon (scripts/make_icon.py draws it)
config.yaml             settings
subtrans/
  app.py                tray app: wires everything together; --selftest headless mode
  pipeline.py           background worker: capture -> OCR -> scoring -> events; lock / unlock
  engine.py             per-frame logic, subtitle state machine, lock-region maths (no Qt)
  ocr.py                RapidOCR wrapper (two-stage detect / recognise)
  tracker.py            cross-frame tracking: static, moving (danmaku), changing spots
  scoring.py            subtitle heuristics and line merging
  framediff.py          frame-change check and video-area estimate
  dedupe.py             fuzzy "is this the same subtitle" matching
  ocrfix.py             safe fixes for common OCR misreadings before translation
  capture.py            mss / dxcam capture: monitor / window / region / locked band
  translate/            google, mymemory, local (llama-server), deepl, claude, deepseek + cache + background service
  ui/                   control window, overlay, debug view, region picker, settings dialog
  win32.py, hotkeys.py  ctypes Win32 calls (click-through, capture exclusion, RegisterHotKey)
  samples.py            synthetic Bilibili-like frames for tests
scripts/
  demo_ocr.py           print what the OCR sees and how it scores it
  fake_player.html      test page with timed subtitles and danmaku
  create_shortcuts.ps1  Desktop + Start menu shortcuts
  make_icon.py          draws assets/icon.ico
  get_local_model.py    downloads + verifies the offline translator's files into models/
  eval_translators.py   times and scores the local models on the test captions
tests/
  data/translation_refs.json   167 OCR'd captions with reference translations
```

## License

The code is under the [MIT License](LICENSE).

The files `scripts\get_local_model.py` downloads are not part of this repository and come under their own licenses: llama.cpp (MIT), Qwen2.5-1.5B-Instruct (Apache-2.0), Hy-MT2-1.8B (Apache-2.0) and Index-Translate-2B (Apache-2.0). The online translators are third-party services with their own terms; the Google and MyMemory ones are used without a key, within their free limits.

This project is not affiliated with Bilibili, Google, Tencent, Alibaba, DeepL, DeepSeek or Anthropic.
