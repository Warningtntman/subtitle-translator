"""Download the files for the offline ("local") translator into models/ and check their hashes.

    .venv\\Scripts\\python.exe scripts\\get_local_model.py             Qwen2.5 (the default model)
    .venv\\Scripts\\python.exe scripts\\get_local_model.py hy-mt2      Hy-MT2 instead
    .venv\\Scripts\\python.exe scripts\\get_local_model.py index       Index-Translate instead
    .venv\\Scripts\\python.exe scripts\\get_local_model.py all         all three (names can be combined)

* Qwen2.5-1.5B-Instruct, Q4_K_M GGUF (1.1 GB) from Hugging Face (Qwen/Qwen2.5-1.5B-Instruct-GGUF):
  faster
* Hy-MT2-1.8B, Q4_K_M GGUF (1.1 GB) from Hugging Face (tencent/Hy-MT2-1.8B-GGUF, Apache-2.0): a
  translation model, better translations, about 0.14 s slower per line
* Index-Translate-2B, Q4_K_M GGUF (1.3 GB) from Hugging Face (IndexTeam/Index-Translate-2B-GGUF,
  Apache-2.0): Bilibili's translation model, best translations, about 0.8 s slower per line
* llama.cpp b12277 Windows build (38 MB zip) from GitHub (ggml-org/llama.cpp releases), always

Files that are already there and match their SHA-256 are skipped.
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

FILES = [
    {
        "model": "qwen",
        "url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "path": MODELS / "qwen2.5-1.5b-instruct" / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "sha256": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    },
    {
        "model": "hy-mt2",
        "url": "https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF/resolve/main/Hy-MT2-1.8B-Q4_K_M.gguf",
        "path": MODELS / "hy-mt2-1.8b" / "Hy-MT2-1.8B-Q4_K_M.gguf",
        "sha256": "dc5f44fcf1fa496ee7ad725982c0c8c553a4de00259b53af84c4b89fb0c06699",
    },
    {
        "model": "index",
        "url": "https://huggingface.co/IndexTeam/Index-Translate-2B-GGUF/resolve/main/Index-Translate-2B.Q4_K_M.gguf",
        "path": MODELS / "index-translate-2b" / "Index-Translate-2B.Q4_K_M.gguf",
        "sha256": "044b313d29342bd3b2c77cbb64023ca0d209bd9b3247763f9d162767ef2d746a",
    },
    {
        "url": "https://github.com/ggml-org/llama.cpp/releases/download/b12277/llama-b12277-bin-win-vulkan-x64.zip",
        "path": MODELS / "llama.cpp-vulkan" / "llama-b12277-bin-win-vulkan-x64.zip",
        "sha256": "654a08ae224e581832dc7d0bcf5741a23b2a2ace22381e29461d1721de06f3f5",
        "extract_to": MODELS / "llama.cpp-vulkan",
        "marker": MODELS / "llama.cpp-vulkan" / "llama-server.exe",
    },
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def main(argv: list[str]) -> int:
    want = {a.lower() for a in argv} or {"qwen"}
    names = {"qwen", "hy-mt2", "index"}
    if "all" in want:
        want = names
    unknown = want - names
    if unknown:
        print(f"unknown model {', '.join(sorted(unknown))}: use qwen, hy-mt2, index or all")
        return 2
    for item in FILES:
        if item.get("model") and item["model"] not in want:
            continue
        path: Path = item["path"]
        marker: Path | None = item.get("marker")
        if marker is not None and marker.exists():
            print(f"ok      {marker.relative_to(ROOT)} (already installed)")
            continue
        if path.exists() and sha256(path) == item["sha256"]:
            print(f"ok      {path.relative_to(ROOT)}")
        else:
            print(f"get     {item['url']}")
            download(item["url"], path)
            got = sha256(path)
            if got != item["sha256"]:
                path.unlink(missing_ok=True)
                print(f"ERROR   SHA-256 mismatch for {path.name} (got {got}); file deleted")
                return 1
            print(f"ok      {path.relative_to(ROOT)} (SHA-256 verified)")
        if item.get("extract_to"):
            with zipfile.ZipFile(path) as z:
                z.extractall(item["extract_to"])
            path.unlink()
            print(f"ok      extracted to {Path(item['extract_to']).relative_to(ROOT)}")
    print("\nDone. Pick 'Local (offline)' as the translator in the app, and the model next to it.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
