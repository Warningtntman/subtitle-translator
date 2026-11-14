"""Compare the offline translator's models on real captions: speed and a score against reference
translations.

    .venv\\Scripts\\python.exe scripts\\eval_translators.py                  every model in models\\
    .venv\\Scripts\\python.exe scripts\\eval_translators.py qwen index       just these (qwen, hy-mt2, index or a .gguf path)
    .venv\\Scripts\\python.exe scripts\\eval_translators.py --save out\\      also keep each model's translations

The test set is tests/data/translation_refs.json: 167 different captions OCR'd from five recordings
of Bilibili fan animations, each with what the caption really says (OCR misreads fixed) and a
reference English subtitle. Lines are translated one at a time through the app's own translator
(LocalLLMTranslator: the model's prompt format, retry and clean-up), the way the app does it.

The score is chrF (character n-gram F-score, 0-100) against the reference, taking the better of
the reference for the intended line and, for misread lines, the reference for the OCR text as given.
It is a rough, repeatable measure: good for spotting a change, not a substitute for reading the
translations. Times depend on what else the computer is doing; the README's figures were measured
with the screen OCR running alongside.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REFS = ROOT / "tests" / "data" / "translation_refs.json"
SHORT_NAMES = {"qwen": "qwen2.5", "hy-mt2": "hy-mt2", "index": "index-translate"}


def chrf(hyp: str, refs: list[str], n: int = 6, beta: float = 2.0) -> float:
    """chrF (0-100) of ``hyp`` against the best-matching reference. Case and spaces are ignored."""
    def grams(s: str, k: int) -> Counter:
        s = "".join(s.lower().split())
        return Counter(s[i:i + k] for i in range(len(s) - k + 1))

    best = 0.0
    for ref in refs:
        if not ref:
            continue
        precisions, recalls = [], []
        for k in range(1, n + 1):
            h, r = grams(hyp, k), grams(ref, k)
            if not h or not r:
                continue
            m = sum((h & r).values())
            precisions.append(m / sum(h.values()))
            recalls.append(m / sum(r.values()))
        if not precisions:
            continue
        p, rc = statistics.mean(precisions), statistics.mean(recalls)
        f = 0.0 if p + rc == 0 else (1 + beta ** 2) * p * rc / (beta ** 2 * p + rc)
        best = max(best, f)
    return 100.0 * best


def pick_models(names: list[str]) -> list[str]:
    from subtrans.translate import find_models

    found = find_models()
    if not names:
        return found
    out = []
    for name in names:
        if name.endswith(".gguf"):
            out.append(name)
            continue
        key = SHORT_NAMES.get(name.lower(), name.lower())
        match = [m for m in found if key in Path(m).name.lower()]
        if not match:
            sys.exit(f"no model matching {name!r} in models\\ (found: {', '.join(found) or 'none'})")
        out.extend(match)
    return out


def run_model(model: str, refs: list[dict], threads: int, gpu_layers: int = 0) -> list[dict]:
    from subtrans.config import LocalCfg
    from subtrans.translate import TranslationError
    from subtrans.translate.local import LocalLLMTranslator

    tr = LocalLLMTranslator(LocalCfg(model=model, threads=threads, gpu_layers=gpu_layers))
    ok, why = tr.available()
    if not ok:
        sys.exit(why)
    try:
        tr.warmup()
        rows = []
        for r in refs:
            t0 = time.perf_counter()
            try:
                out = tr.translate(r["ocr"], [])
            except TranslationError:
                out = ""
            rows.append({"i": r["i"], "ocr": r["ocr"], "out": out, "s": round(time.perf_counter() - t0, 3)})
        return rows
    finally:
        tr.close()


def score(rows: list[dict], refs: list[dict]) -> dict:
    by_i = {r["i"]: r for r in refs}
    groups: dict[str, list[float]] = {"all": [], "clean": [], "misread": []}
    for row in rows:
        ref = by_i[row["i"]]
        s = chrf(row["out"], [ref.get("ref_en") or "", ref.get("ref_en_ocr") or ""])
        row["chrf"] = round(s, 1)
        groups["all"].append(s)
        groups["clean" if ref.get("kind") in ("clean", "sign") else "misread"].append(s)
    times = sorted(r["s"] for r in rows)
    return {"median_s": statistics.median(times), "p90_s": times[int(0.9 * (len(times) - 1))],
            **{k: (statistics.mean(v) if v else float("nan")) for k, v in groups.items()},
            "n_clean": len(groups["clean"]), "n_misread": len(groups["misread"])}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="*", help="qwen, hy-mt2, index or a .gguf path (default: all in models\\)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for the model (the app uses 4)")
    ap.add_argument("--gpu-layers", type=int, default=0,
                    help="model layers to run on the GPU (llama.cpp -ngl; 99 = all, 0 = CPU only)")
    ap.add_argument("--save", type=Path, help="folder to write each model's translations to")
    ap.add_argument("--limit", type=int, default=0, help="only the first N captions (quick check)")
    a = ap.parse_args(argv)
    refs = json.loads(REFS.read_text(encoding="utf-8"))
    if a.limit:
        refs = refs[: a.limit]
    results = []
    for model in pick_models(a.models):
        from subtrans.translate import model_label

        print(f"{model_label(model)}: translating {len(refs)} captions...", flush=True)
        rows = run_model(model, refs, a.threads, a.gpu_layers)
        s = score(rows, refs)
        results.append((model_label(model, detail=False), s))
        if a.save:
            a.save.mkdir(parents=True, exist_ok=True)
            with (a.save / (Path(model).stem + ".jsonl")).open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print()
    print(f"{'model':<22}{'median':>8}{'p90':>8}{'chrF':>7}{'clean':>7}{'misread':>9}")
    for name, s in results:
        print(f"{name:<22}{s['median_s']:>7.2f}s{s['p90_s']:>7.2f}s{s['all']:>7.1f}{s['clean']:>7.1f}{s['misread']:>9.1f}")
    if results:
        s = results[0][1]
        print(f"\n{s['n_clean']} clean captions, {s['n_misread']} misread/garbled/partial ones. chrF: 0-100, higher is better.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
