# Changelog

The version is in `subtrans/version.py` and shows in the control window's title bar, the tray tooltip and the first line the app writes to `subtrans.log`. `python run.py --version` prints it. When a newer version has been saved to disk while the app is running, the control window says so: restart the app to use it.

## 1.11.0 - 2027-01-01

Fixes from a review of the user interface, and three scanning faults at OCR intervals under 0.35 s. The scanning numbers come from simulated videos, as in 1.10.0.

Short OCR intervals:

- **An interval of 0.1 to 0.3 s now finds as many subtitles as 0.4 s**: danmaku was recognised by how far it moves between two scans, and the video area by how much of the picture changes between two; with the scans close together both were too little. At 0.1 s, danmaku was shown as subtitles and the video area was lost. Without danmaku, 7.4% of the captions are missed at 0.1 s instead of 13.3% (7.4% at 0.4 s, as before). In a small window, where the scans really are 0.11 s apart, it is 7.9% instead of 32.1%. With danmaku, 104 wrong lines are shown at 0.1 s instead of 431 (112 at 0.4 s, as before). At 0.4 s, videos without danmaku give exactly the same captions as 1.10.0; with heavy danmaku, slightly fewer wrong lines are shown.
- **Danmaku just coming in at the right edge is no longer shown by its first characters** ("这个", "前方高"): with scans 0.1 s apart, the second look confirmed it as a caption although it had moved on. In a test video played to the real app at 0.1 s, 1.10.0 showed 20 wrong pieces; this version showed none in one run and one in another.

Control window:

- **The mouse wheel no longer changes settings**: turned over a dropdown, it switched the translator, the model or the capture source at once. The arrow keys on a closed dropdown open its list instead of stepping through it.
- **The dot is green only while it is really scanning**. It stayed green, with "Running" and old figures, while the captured window was closed or minimised, while scans failed and while the OCR models were loading. The status line now says which of these it is, and the tray tooltip says the same.
- **The caption panel shows every caption on screen**, each with its own translation, its error, or "translating...". Captions that have ended stay readable but dimmed. Before, "translating..." could stay for good, and with two captions a failed one hid the good one or the other way round. Long captions get smaller, then scroll, and no longer make the window taller for good.
- **A translator that can't work says why until you change it**: "ANTHROPIC_API_KEY not set" was replaced at once by "Translator: claude".
- **Less** makes the window about half as high: the captions and the main buttons. Size and form are remembered.
- **Copy** puts the Chinese and its translation on the clipboard. (Selected text was deselected by the next caption.)
- "Show all text" is suggested when nothing has been found for 30 s.
- Every button has a tooltip that says what it does, and the fields have Alt letters. Colours are readable in the light and the dark theme.

Overlay:

- **Hotkeys answer on the screen**: "Paused (Ctrl+Alt+P resumes)" shows for a moment near the top of the screen, so you see it with a fullscreen video too. Switching the overlay off says so as well.
- **Two captions close together no longer cover each other's translation**: captions side by side share the room between them, others move up or down by as much as is needed. Very long translations stay on the screen.
- **With a transparent background, the English goes above the Chinese line** instead of white on white over it (beside it, for a vertical column), and never over another caption's Chinese. A vertical caption gets a box about its own size, no longer one about ten times as large.
- **A better reading of the same line no longer makes the translation flicker**: it stays up until the better one is translated, 4 s at most. After switching the translator, model or language, the captions on screen are translated again.
- Where a translation failed, the overlay says "translation failed" under the Chinese. Long translations are split into lines of similar length, without one word left over. The overlay can't be dropped partly off the screen, where it jumped back to its old place.

Settings, tray menu and capture source:

- **Both font sizes can be set**: "Overlay font size" did nothing with the overlay on the subtitle, which has its own size.
- **Settings no longer blocks the rest of the app.** The region picker, opened from the tray meanwhile, didn't react. OK saves only what you changed there, so it doesn't undo what was changed elsewhere, and it can be open only once.
- Settings has names for translators and languages, a list of the local models and a percentage beside the sliders. Fields that the chosen translator doesn't use are greyed out, and the reason why a translator isn't available is no longer cut off. An empty model name isn't saved.
- **Picking the capture source that is already in use keeps the lock**, and another one says "(unlocked)" if it was locked. A cancelled picker no longer leaves the wrong entry ticked.
- While the overlay is being moved, the tray menu says "Save overlay position", and Quit saves the new place.
- A hotkey that doesn't work is named by its keys, with the reason: used by another program, a key that doesn't exist, or the same keys set twice.

Show all text:

- The boxes go when scanning is paused or the window is gone, and a line says what it is waiting for. They stayed on the screen, over whatever was there by then.
- Labels stay on the screen and start with the score, which was cut off at the right edge.

## 1.10.0 - 2026-12-25

Fixes and speed-ups from a second review of the whole program. The numbers come from generated screens and simulated danmaku, not from a new recording. Over 200 random simulated videos with 12 kinds of captions, 316 of 3189 captions were missed instead of 623, and 989 wrong lines were shown instead of 3552. In 60 fullscreen videos made of still pictures, 167 of 1646 were missed instead of 360.

Captions and danmaku:

- **Danmaku coming in from the right is no longer shown as a subtitle**: while a comment is still entering, its right end stays at the edge of the video and its box only gets wider, which didn't count as moving. In simulations with Chinese danmaku and no captions at all, 99–527 of about 550 comments were shown as subtitles, depending on their size; now 0–3.
- **A caption that comes up where a danmaku just was is shown**: it took over the danmaku's "moving" mark, which was never cleared, so neither it nor the captions after it at that spot appeared. With random danmaku, 45–86 of 300 captions were lost where captions and danmaku are about the same size; now 3–4.
- **Going fullscreen no longer loses the subtitles for over a minute**: scene cuts in the small player had fixed the video area there, and it was kept for 150 scans, with the captions below it. The first line shown came 83 s late in a simulation. It now takes about three changes of the whole screen (2 scans while the picture moves).
- **A menu or dialog opened and closed over a still picture isn't taken for the video**: the two changes looked like two scene cuts.
- **Captions stay up while a video in a window is paused**: the area where things move faded in the parts that move least, often the bottom, and the caption was then outside "the video". Danmaku that stops because of the pause isn't shown as captions.
- **Text beside the player no longer joins a caption**: a caption near the edge of the player was joined with page text next to it at the same height (a chat, a list of videos).
- **Short lines that share characters with the last one are translated** (是吗 → 是的, 好的 → 好吧, 我知道了 → 我不知道): they were taken for a misreading of the line before, and its English stayed up. When OCR is sure of both readings, a second look at the new line now decides.
- **A changed line can't keep its old translation**: whether a box still held the same text was judged from a 64-bit fingerprint of its pixels, which missed a third or more of changes of one or two characters, and everything in the lower half of a vertical line. A small copy of the pixels is compared instead.
- **The best candidate is always read**: with eight or more danmaku a little taller than the caption inside a small player, the caption was never read at all.
- A second caption no longer flickers or stays behind when the first one ends, is read again more surely, or is a longer line with the same words in it.
- A caption away from the bottom, on a still picture, gets its second look at the next scan instead of up to 2 s later, and stays up while the video is paused.
- Vertical columns are joined only when they stand side by side, and in the right order. Blanking out Latin letters no longer cuts into a column's width.
- OCR clean-up before the local model leaves 买一送一, 三缺一, 百里挑一, 令年轻人 and the like alone.

Windows, monitors and settings:

- **Window capture survives the lock screen**: after a few failed grabs the window was looked up again by the title it had when you picked it, so if a new video had started, scanning ended with "window not found".
- **Picking a window picks that window**: the first window whose title merely contained the picked one was used. A window hidden to the tray no longer counts as visible, and the app's own windows aren't offered.
- **The overlay follows the monitor** picked in the tray menu or control window, and moves with the player when the window moves. Monitors plugged in later show up in the control window, and with the main display listed second the overlay no longer lands on the other one.
- **Lock right after Unlock** saves the right band, and a locked band of which less than 70% still fits the window isn't used.
- **Fast capture (dxcam) keeps working after a change of resolution**, instead of silently switching to the slower method.
- **Restarting right after Quit works**: while the old copy finished a translation, the new one said "already running" and closed.
- Start-up problems (a missing API key, an unknown translator, a bad ignore pattern) are shown in the window instead of only in the log, and "scan failed; retrying" stays up for as long as that's true.
- Pressing OK in Settings saves only what you changed. Opacity crept down 1% each time, and a scan interval or font size outside the slider's range was cut to fit.
- `--no-state` no longer writes to `state.json`.
- Overlay text: long Chinese lines with a space in them wrap, and a line with `<` or `&` in it shows as it is.

Translators:

- **An answer from the last model isn't saved as the new model's** when you switch while a line is being translated.
- Quotes are only removed when they wrap the whole line (「好」和「不好」 lost its outer ones), a line that is the same in Traditional Chinese isn't rejected as untranslated, several lines refused by Google at once count as one refusal, and a line sent again to a new translator no longer gets itself as context.
- The window names the translator that really answered (MyMemory when Google refuses).
- Lines the local models translated before are translated once more, because the clean-up changed.

Speed:

- **A paused video or still page costs next to nothing**: a picture that is exactly the same as on the last scan isn't searched or read again. The check every 2 s takes 12 ms instead of 318, and in 16 s of a still screen the app used 1.5 s of CPU time instead of 8.1.
- **Text boxes are read side by side**, four at a time, or two while the local model shares the CPU. The results are identical: 8 boxes take 69 ms instead of 136 (93 with two).
- **Fewer boxes are read again**: a caption found a few pixels off from the last scan is recognised as the same one (5 readings per scan instead of 7–8), and the area around the player is searched again only when something changed there.
- **Preparing the picture for text detection** takes 3 ms instead of 25, bit for bit the same.
- Together, a scan of a 2256x1504 screen takes 245 ms instead of 297 with the player in a window, and 229 instead of 282 fullscreen (4 OCR threads, danmaku on).
- **The local models are 4–17% faster on the CPU**: llama.cpp's Vulkan build used the graphics chip a little even with no layers on it. Median per line: Hy-MT2 460 → 382 ms, Index-Translate 1116 → 935 ms, Qwen 331 → 317 ms. About a quarter of the lines are worded differently, scoring the same or slightly better against the reference translations.
- Tried and dropped: onnxruntime's memory arena (8–20 ms per scan for about 200 MB more memory), and a single-threaded reader for each box (slower with one or two boxes on screen).

## 1.9.0 - 2026-11-14

Fixes from a review of the whole code base.

- **Fullscreen videos with heavy danmaku show subtitles again**: when most text boxes weren't where they were on the last scan, the tool took it for a window switch or scroll and started over. Fast danmaku does that by itself: a comment that moves more than about a third of its length between scans never lines up with itself. In a fullscreen video with little other text that happened on every scan, so no subtitle was ever confirmed. In a simulation with 10–25 danmaku crossing the screen in 8 s, the laptop's 0.55 s scans showed 0 of 14 subtitles; now all 14. A layout change now also needs the text that stood still on earlier scans to be gone, or the screen to match a page seen before.
- **Switching translator while a line is on screen translates it again**: the old translator was closed under its request, the overlay showed "translation failed" until the next subtitle, and nobody asked the new translator. Lines still waiting for their English, or whose translation failed (no API key, say), now go to the new translator.
- **Settings files can't be left half-written**: `state.json` and `translation_cache.json` were truncated and rewritten in place, so a crash or power cut during a save lost the overlay position, locked region and Settings choices, or every cached line. Both are now written to a temporary file and swapped in. `state.json` was also written by two threads at once, and every minute even when nothing had changed; now it's written under a lock, only when something changed. A cache save that fails (the file locked by another program) is retried at the next save.
- **The overlay can't be stranded off-screen**: a position saved at another display scaling, or on a display that's been unplugged (the Parsec virtual display), could put the overlay below or beside every screen, with translations only showing in the control window. It now goes back to its default place, and a long line near a screen edge is kept on that screen.
- **Changing the monitor in Settings clears the old locked region**: the app kept scanning the band on the old monitor while the status said "monitor 2 (locked)". Settings also no longer saves monitor 1 when the configured monitor is unplugged and you press OK for something else, and changing the scan interval or capture method no longer throws away what the app has learnt about the screen.
- **Claude, DeepSeek and DeepL get the line before as context**: previous lines were remembered when their translation finished, so a line arriving while the one before was still translating went without it.
- **`danmaku: off` in `config.yaml` means off**: YAML reads a bare off / on as false / true, which matched neither and silently meant auto.
- **"Can't lock yet" shows every time you press Lock**: a message identical to the last one was dropped, so a second press seemed to do nothing.
- **Faster fullscreen scans**: with the player as wide as the screen (fullscreen, even with letterbox bars, or a full-width player), the area around the video was searched at the same scale as the whole screen anyway, and a second pass over a small copy of the screen found nothing to keep. The whole screen is now searched in one pass: 280 ms instead of 347 ms on a 2256x1504 frame.
- **Short caption changes on a still scene are scanned right away**: the tiny copy that tells whether the screen changed is 320 px wide, where a short line of small captions (你好 → 再见, 是吗 → 是的) changes too few pixels, so the new line waited up to 2 s for the next forced scan. Where captions appear (the bottom 40% of the video, and a strip through each caption on screen) is now also compared at full size, which takes 1.6 ms.
- **The local model is found ready up to 1 s sooner**: on Windows, connecting to a port nobody listens on yet takes the whole timeout, so the start-up check ran every 1.2 s instead of every 0.2 s. That applies at start-up and on every model switch.
- **Requests to the local model never go through a proxy**: a proxy set in Windows or the environment (a VPN, say) that doesn't exempt 127.0.0.1 would have received every request, and the model would "not start".
- Tried and dropped: translating a guessed line on the CPU only while the model is idle, because the guess slows down a line that is translating. Replaying a 6-minute Bilibili recording in real time with OCR and Qwen on the laptop's CPU, twice each way, the rule never held a guess back (5–9 per run), and the wait for each line's English was the same within run-to-run noise (median 0.41–0.55 s).

## 1.8.2 - 2026-11-14

- **The GPU warm-up covers every size of work a line needs**: llama.cpp's Vulkan build compiles GPU code for each size of work the first time it meets it, which is what stalled lines for 7–14 s before 1.8.1. The warm-up line only covered one size. After the first line, the unchanged start of the prompt is reused and only the rest is processed: 5–28 tokens for Qwen's 167 test captions where the warm-up line was 52, and 1–8 tokens for 90 of Hy-MT2's, where it was 21 (Index-Translate, at 82–110 against 82, was already covered). On the GPU the warm-up now also processes pieces of every size from 1 to 8 tokens, each of which needs its own GPU code, and a spread up to 256, before the first caption instead of in the middle of a video. NVIDIA's driver keeps compiled code until its next update, which is why the stall hadn't shown on the PC that ran the benchmark; after a driver update it would have. On the Radeon 840M the extra warm-up takes about 3 s in the background; the CPU is unchanged.
- **Switching the GPU checkbox while the app runs also sets OCR's thread count**: OCR picked its thread count once, at start-up, so turning the GPU off mid-session left OCR on its full count next to the model's 4 CPU threads until a restart. OCR is now rebuilt with the right count when the translator moves to or from the CPU (choosing or leaving the local translator, too), which pauses scanning for about a second. What the app has learnt about the screen is kept.

## 1.8.1 - 2026-11-13

- **No more 7–14 s stalls on the GPU**: when 3 captions came in together, Index-Translate on the GPU took 11.4 s for all three, and the next line waited behind them (6.9 s in the control window). llama.cpp batched the lines, and its Vulkan backend compiles the GPU code for each batch size the first time that size comes up. On the GPU the model now takes one line at a time (`--parallel 1`): 3 lines at once finish in 0.2–0.35 s, and nothing needs compiling after the start-up warm-up. The CPU is unchanged.

## 1.8.0 - 2026-11-13

- **Local translator on the GPU**: a new checkbox in Settings, **Run the local model on the GPU**, runs the offline model on the graphics card through llama.cpp's Vulkan build (`local.gpu_layers: 99`). It is saved in `state.json`, so it applies to that PC only. On an RTX 3060 Ti, with the app scanning alongside, a line took 0.06 / 0.08 / 0.12 s (Qwen / Hy-MT2 / Index-Translate) against 0.47 / 0.67 / 0.80 s on the CPU, with translations as good. Laptop graphics like the Radeon 840M stay slower than the CPU, so it is off by default. Switching it restarts the model at once.
- With the model on the GPU, OCR no longer holds back to 4 CPU threads to leave room for it.
- The log says whether the local model started on the GPU or the CPU.
- `scripts\eval_translators.py --gpu-layers 99` benchmarks the models on the GPU.

## 1.7.2 - 2026-11-13

- **Settings: the translator's status wraps** onto more lines instead of running off the side of the window, so a long message such as "llama-server not found at <path>" can be read in full. A long path breaks after its `\` or `/`.

## 1.7.1 - 2026-11-13

- **OCR uses about a third less CPU**: onnxruntime's worker threads kept spinning on a core after each step while they waited for the next one, and the text finder's and the reader's thread pools each did so while the other model ran. They now sleep while they wait. On the danmaku recording, with Qwen translating a line every 1.2 s alongside, the app's share of all 12 CPU threads fell from about 50% to about 37.5% and Qwen's translations got about 20% faster (420–446 ms against 538–543 ms). Scans kept their speed when the model was idle (570 ms against 590 ms) and were about 50 ms slower only while a translation ran at the same moment. The same captions were picked.

## 1.7.0 - 2026-11-12

- **Vertical captions are translated**: text written top to bottom in a column (an end card with "今日的胜负：" on one side and "阿米娅胜利" on the other) was read but never shown. Its size was judged by the column's height, so it looked like oversized text and failed the off-centre caption rule. A box at least 1.5 times taller than wide now has the column's width as its character size, for scoring and for the overlay's font. The text detector often cuts a column's first character off into a box of its own, which reads as nothing ("今" + "日的胜负"); such pieces are joined back on before reading. Two vertical captions are listed right to left, the way vertical Chinese is read.
- **今 read as 令** at the start of a phrase ("令日的胜负", "令天") is fixed before the local model translates it; "下令日夜兼程", "令天下" and "命令" are left alone.

## 1.6.0 - 2026-11-12

Fixes from a review of the whole program:

- **Pause works again**: it raised an error, so scanning stopped while the window still said "Running" and the last translation stayed on screen. Pausing now takes every caption down, and after Resume the line on screen is shown again.
- **A translation could get stuck on "translating…"** when the line's first sighting and its confirmed reading differed only in punctuation or spacing ("你好，世界！" / "你好世界"): the early translation was ready but wasn't matched to the caption.
- **Scanning no longer stops for good after one failed screen grab** (lock screen, a UAC prompt, a display change): it retries, and gets a fresh screen grabber if it keeps failing.
- **Captions are taken down when the captured window is minimised or closed**, instead of staying on screen.
- **Window capture keeps its window when the page title changes** (the next video), and at start-up a window whose saved title is gone is found by its program ("… - Google Chrome") if there is only one.
- **Monitor changes are picked up while running** (resolution change, a monitor plugged in or out).
- **A locked band that no longer fits** (window resized, monitor gone) is no longer scanned as if locked: the whole source is scanned normally, and the status line says so.
- **The lock, the settings and the translation cache are saved as you go** (the lock at once, the rest every minute and when Windows shuts down), not only on Quit.
- **The local translator into Japanese or Traditional Chinese** no longer mistakes every translation for the Chinese echoed back.
- **Switching local models can't leave the old model running** in the background (over 1 GB of memory) if it was still starting up.
- **The watermark memory only learns from the video's corners**, not from browser tab titles before the video is found, and starts afresh on a new page.
- **A damaged `state.json` or `translation_cache.json`** (valid JSON of the wrong shape) is ignored instead of breaking settings or start-up.
- **Google's MyMemory fallback** is cached as MyMemory's, so its answers aren't served as Google's once Google works again.

Also new:

- **Misread captions**: when OCR catches a caption still animating in, it often misreads a character (溥士人呢, 鲸鱼不生立); the next scan reads it right with much higher confidence. A surer reading of the same line, within 2 seconds of it appearing, now replaces the first one (`SubtitleState`, using the OCR's per-character confidence, which costs nothing extra). Before the local model translates a line, safe fixes are made: a dash read as 一 ("兄弟一", translated as "Brother one"), 呜 read as 鸣, a doubled stutter syllable (难难道说); a line that is only an exclamation ("嗯……", "呜呜呜") is translated from a table instead of by the model. On the 31 misread or partial test captions this lifted the graded score from 1.23 / 1.42 / 1.87 to about 1.75 / 1.94 / 2.26 (Qwen / Hy-MT2 / Index-Translate), with no clean line made worse and no extra time per line.
- **Translation benchmark**: `scripts\eval_translators.py` runs the local models over 167 real captions (`tests/data/translation_refs.json`, with what each caption really says and a reference translation) and reports speed and a chrF score. Graded line by line against the references, the three local models averaged 2.56 (Index-Translate), 2.18 (Hy-MT2) and 1.90 (Qwen) out of 3.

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
