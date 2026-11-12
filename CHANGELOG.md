# Changelog

The version is in `subtrans/version.py` and shows in the control window's title bar, the tray tooltip and the first line the app writes to `subtrans.log`. `python run.py --version` prints it. When a newer version has been saved to disk while the app is running, the control window says so: restart the app to use it.

## 1.5.0 - 2026-11-12

- **Third local model: Index-Translate-2B**, Bilibili's own translation model (Apache-2.0, 1.3 GB). It gave the best translations of the three on the test captions: natural English, Arknights names and terms (Kal'tsit, Skadi, Originium Arts, operators) and internet slang ("博士你别似了啊" becomes "Doctor, don't die!"). It's also the slowest, about 1.3 s per line while OCR runs, against 0.5 s for Qwen and 0.63 s for Hy-MT2. Pick it next to "Local (offline)" or in the tray menu; `scripts\get_local_model.py index` downloads it. It gets its own prompt format, told that the text is OCR'd subtitles, with its thinking mode switched off.
- Model names in the dropdown say what each is for: Qwen2.5 1.5B (fastest), Hy-MT2 1.8B (better translations), Index-Translate 2B (best translations, slowest).
- A quote inside a translated line is kept: 'called "swearing brotherhood."' no longer loses its closing quote.

## 1.4.0 - 2026-11-11

- **Two local models**: besides Qwen2.5-1.5B, the offline translator can run Tencent's **Hy-MT2-1.8B**, a translation model (Apache-2.0, 1.1 GB). Pick it in the model dropdown next to "Local (offline)" in the control window, or under Translator > Local model in the tray menu; `scripts\get_local_model.py hy-mt2` downloads it. On the 167 captions from the test recordings it got the meaning right on clearly more lines (better on about 45, worse on about 10), at about 0.14 s more per line while OCR runs (0.63 s against 0.49 s). Qwen stays the default and is better at guessing lines the OCR misread. Each model gets its own prompt format, and saved translations are kept per model.
- A Chinese character left in an otherwise translated line is dropped ("Pour me, thank you喵" becomes "Pour me, thank you").

## 1.3.0 - 2026-11-11

- **Text in the video found more reliably**: once the app knows where the video is, it looks for text in the player area at 91% of full size instead of searching the whole screen shrunk to 57%, where stylised captions could get lost (a dark "嗯？" next to another caption was missed). The rest of the page gets a quick pass on a small copy (`ocr.video_detect`, `ocr.page_detect_side`). A scan takes about as long as before. When the video area is guessed too small, which can happen during a still scene, a caption crossing its edge is completed from that page pass, and after a switch to another window the screen is searched again.
- **Lines still appearing**: in quick mode (no danmaku), a line caught while fading in is no longer shown in pieces ("不要说这" + "的话！") or joined half-drawn onto the caption above it. An unsure reading (confidence under `heuristics.quick_min_conf`, 0.85), typical of text mid-fade, waits for a second look. A line shown moments ago is replaced when a fuller reading of it comes in.
- **Watermark**: text seen as the channel watermark in a top corner of the video is remembered, so it isn't taken for a caption when a danmaku line passing through makes its box caption-sized.
- **Switching back to the video page** restores its video area again (the page text it's recognised by had been found on the small copy of the screen, so it no longer lined up).
- **No duplicate early translations**: a line already shown on this scan is no longer also sent for early translation, which made the local translator do the same work two or three times for long captions.

## 1.2.0 - 2026-11-11

- **Faster without danmaku**: a caption somewhere new normally has to be seen on two scans, so that a danmaku line that hasn't started moving yet isn't taken for a caption. A new **Danmaku** setting (control window, tray menu, `heuristics.danmaku`) skips that wait when there's no danmaku, so captions show about one scan (~0.55 s) sooner: **Auto-detect** (default) skips it once no danmaku has been seen for 20 seconds and waits again as soon as danmaku appears; **Off** never waits; **On** always waits. Danmaku is detected as text that keeps sliding left, at least 3 slides within 15 seconds, so a one-off slide (the channel watermark's box changing shape when "bilibili" is read with it) no longer counts.

## 1.1.0 - 2026-11-11

- **Clear translation cache**: a Clear button in Settings (next to the number of saved translations) and an entry in the tray menu. It asks first, then forgets every saved translation, in memory and in `translation_cache.json`, so lines are translated again the next time they appear.

## 1.0.0 - 2026-11-11

First numbered version. It includes:

- **Several captions at once** (up to `heuristics.max_captions`, 3): a top caption and a bottom subtitle, or two speech bubbles, each translated and shown on its own.
- **One-character exclamations** such as "唔……" or "嗯？" count as captions when drawn as big as one.
- **Overlay**: smaller box over the subtitle, 80% opaque, covering the caption's trailing punctuation; optional transparent background; opacity sliders in Settings.
- **Danmaku crossing captions**: English danmaku words are cut out of the Chinese line and the box narrowed to the Chinese part; a box only counts as scrolling when both ends move left together; a misread of the line shown moments ago at the same spot isn't translated again.
- **Finding the video**: scene cuts outline the player even when the picture is mostly still images; switching back to the video page from another window restores its video area at once.
- **Speed**: boxes are read one at a time (a batch is padded to its widest box), box matching is vectorised and the screen capture's colour conversion uses OpenCV, so a scan takes about 0.55 s instead of 0.67 s on a 2256x1504 screen. Off-centre captions start translating on their first sighting.
- **Fast capture** (optional): DXGI desktop duplication through `dxcam`, about 9 ms per grab instead of 55-70 ms.
- **Version number**, with a notice when a newer version is waiting for a restart.
