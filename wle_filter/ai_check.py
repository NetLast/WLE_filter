"""Перевірка на походження зображення (ШІ) за метаданими оригінального файлу.

Нічого не відсіює автоматично: повертає рівень підозри й перелік знайдених ознак,
а рішення лишається за людиною. Працює офлайн, без зовнішніх сервісів.

Сигнали (від сильних до слабких):
  strong — у метаданих є прямий слід генератора або ШІ-мітка (IPTC «trainedAlgorithmicMedia»,
           ім'я генератора в Software/XMP/PNG-тексті, C2PA-маніфест із ім'ям ШІ-інструмента);
  weak   — немає даних камери (EXIF без виробника/моделі/експозиції) у великому файлі
           або є C2PA-маніфест без згадки ШІ (потрібна перевірка c2patool);
  none   — є нормальний EXIF камери й жодних слідів ШІ.
Відсутність EXIF нічого не доводить: його стирають соцмережі та редактори.
"""
from __future__ import annotations

import re
import tempfile
import threading
import time
from pathlib import Path

import requests
from PIL import ExifTags, Image

from . import config, sources

# Підрядки (нижній регістр), що вказують на генератор. Перевіряються в сирих байтах файлу:
# так ловляться EXIF, XMP, PNG-текст і прочитні рядки C2PA-маніфесту.
GENERATOR_MARKS = (
    "midjourney", "dall-e", "dall·e", "stable diffusion", "stablediffusion", "sdxl", "comfyui",
    "automatic1111", "invokeai", "fooocus", "adobe firefly", "firefly", "leonardo.ai", "ideogram",
    "nano banana", "imagen", "gemini", "openai", "chatgpt", "gpt-image", "black forest labs",
    "flux.1", "playground ai", "nightcafe", "dreamstudio", "bing image creator", "copilot designer",
    "krea", "recraft", "runway", "kandinsky", "wombo",
)
# IPTC «Digital Source Type» для ШІ: повністю згенероване або змішане із згенерованим
IPTC_AI = (b"trainedalgorithmicmedia", b"compositewithtrainedalgorithmicmedia",
           b"algorithmicmedia", b"algorithmicallyenhanced")
PNG_PARAMS = (b"parameters\x00", b"prompt\x00", b"workflow\x00", b"invokeai_metadata")

CAMERA_TAGS = {"Make": 271, "Model": 272, "Software": 305, "DateTimeOriginal": 36867,
               "ExposureTime": 33434, "FNumber": 33437, "ISOSpeedRatings": 34855, "LensModel": 42036}
SMALL_PX = 1_000_000          # менші файли не штрафуємо за відсутність EXIF


def _exif(path: Path) -> tuple[dict, tuple[int, int]]:
    with Image.open(path) as im:
        size = im.size
        ex = im.getexif()
        merged = dict(ex)
        try:
            merged.update(ex.get_ifd(0x8769))      # Exif IFD: експозиція, діафрагма, ISO…
        except Exception:
            pass
    return {name: merged.get(tag) for name, tag in CAMERA_TAGS.items() if merged.get(tag) not in (None, "")}, size


def analyze_file(path: str | Path) -> dict:
    """{level: strong|weak|none, signals: [{code, strong, text}], exif: {...}, size: [w, h]}"""
    path = Path(path)
    signals: list[dict] = []

    def add(code: str, text: str, strong: bool):
        if not any(s["code"] == code for s in signals):
            signals.append({"code": code, "strong": strong, "text": text})

    try:
        exif, size = _exif(path)
    except Exception as e:                              # пошкоджений або нерозпізнаний файл
        return {"level": "none", "signals": [], "exif": {}, "size": None, "error": str(e)[:100]}

    raw = path.read_bytes()
    low = raw.lower()

    for mark in IPTC_AI:
        if mark in low:
            add("iptc_ai", "У метаданих є мітка ШІ (IPTC Digital Source Type)", True)
            break
    found = sorted({m for m in GENERATOR_MARKS if m.encode() in low})
    if found:
        add("generator", "Згадано генератор: " + ", ".join(found[:4]), True)
    if any(p in raw for p in PNG_PARAMS):
        add("gen_params", "Є службові поля генератора (parameters / prompt / workflow)", True)
    if b"c2pa" in low or b"jumbf" in low or b"contentcredentials" in low:
        if not found:
            add("c2pa", "Є C2PA (Content Credentials) без згадки ШІ; перевірте c2patool", False)
        else:
            add("c2pa_ai", "C2PA-маніфест із згадкою ШІ-інструмента", True)

    soft = str(exif.get("Software", ""))
    if soft and re.search(r"photoshop|lightroom|gimp|capture one|darktable|snapseed|affinity", soft, re.I):
        signals.append({"code": "editor", "strong": False, "text": f"Оброблено в редакторі: {soft}"})
        signals[-1]["info"] = True                      # довідково, на рівень не впливає

    has_camera = bool(exif.get("Make") or exif.get("Model"))
    has_exposure = bool(exif.get("ExposureTime") or exif.get("FNumber") or exif.get("ISOSpeedRatings"))
    big = size[0] * size[1] >= SMALL_PX
    if not has_camera and not has_exposure and big and not any(s["strong"] for s in signals):
        add("no_exif", "Немає даних камери (виробник, модель, експозиція)", False)

    level = "strong" if any(s["strong"] for s in signals) else \
            "weak" if any(not s["strong"] and not s.get("info") for s in signals) else "none"
    return {"level": level, "signals": signals, "exif": {k: str(v)[:60] for k, v in exif.items()},
            "size": list(size)}


# ─── Додаткові класифікатори (гачок) ─────────────────────────────────────────
# Сюди можна зареєструвати функцію path -> {"name": ..., "score": 0..1}; за замовчуванням порожньо.
CLASSIFIERS: dict = {}


def run_classifiers(path: Path) -> list[dict]:
    out = []
    for name, fn in CLASSIFIERS.items():
        try:
            r = fn(path)
            if r:
                out.append({"name": name, **r})
        except Exception as e:
            out.append({"name": name, "error": str(e)[:80]})
    return out


# ─── Фонове сканування прогону ───────────────────────────────────────────────
def original_urls(session: requests.Session, titles: list[str]) -> dict[str, str]:
    """Прямі URL оригіналів Commons за назвами файлів (пачками по 50)."""
    out: dict[str, str] = {}
    for i in range(0, len(titles), 50):
        batch = titles[i:i + 50]
        data = sources._api_get(session, {"action": "query", "titles": "|".join(batch),
                                          "prop": "imageinfo", "iiprop": "url"})
        q = data.get("query", {})
        norm = {n["to"]: n["from"] for n in q.get("normalized", [])}
        for p in q.get("pages", []):
            ii = (p.get("imageinfo") or [{}])[0]
            if ii.get("url"):
                out[norm.get(p["title"], p["title"])] = ii["url"]
    return out


HEAD_BYTES = 1_500_000     # EXIF/XMP/C2PA лежать на початку файлу, повний оригінал не потрібен
PAUSE_S = 1.0              # пауза між файлами, щоб не впиратися в ліміт Wikimedia


def fetch_head(session: requests.Session, url: str, dest: Path, nbytes: int = HEAD_BYTES) -> None:
    """Качає лише початок файлу (Range), поважає Retry-After, швидко здається при 429."""
    last = "download_failed"
    for attempt in range(4):
        try:
            r = session.get(url, headers={**config.HTTP_HEADERS, "Range": f"bytes=0-{nbytes - 1}"},
                            timeout=25, stream=True)
            if r.status_code in (200, 206):
                buf = bytearray()
                for chunk in r.iter_content(65536):
                    buf += chunk
                    if len(buf) >= nbytes:
                        break
                r.close()
                dest.write_bytes(bytes(buf))
                return
            if r.status_code == 429:
                try:
                    wait = float(r.headers.get("Retry-After", ""))
                except ValueError:
                    wait = 5 * (attempt + 1)
                r.close()
                last = "download_failed: 429 (ліміт Wikimedia)"
                time.sleep(min(wait, 30))
                continue
            r.close()
            raise RuntimeError(f"download_failed: HTTP {r.status_code}")
        except requests.RequestException as e:
            last = f"download_failed: {type(e).__name__}"
            time.sleep(2)
    raise RuntimeError(last)


class AiScanner:
    """Читає початок оригіналів (для Commons — у тимчасову теку, видаляє після перевірки)
    і зберігає знайдені ознаки в таблицю ai_checks."""

    def __init__(self, store):
        self.store = store
        self._state: dict[int, dict] = {}
        self._lock = threading.Lock()

    def state(self, run_id: int) -> dict:
        return dict(self._state.get(run_id) or {"status": "idle", "done": 0, "total": 0})

    def start(self, run_id: int, images: list[dict], session=None, stop: threading.Event | None = None) -> bool:
        with self._lock:
            if self._state.get(run_id, {}).get("status") == "running":
                return False
            self._state[run_id] = {"status": "running", "done": 0, "total": len(images), "message": ""}
        threading.Thread(target=self._run, args=(run_id, images, session or requests.Session()),
                         daemon=True, name=f"wle-ai-{run_id}").start()
        return True

    def join(self, run_id: int, timeout: float = 60):
        for t in threading.enumerate():
            if t.name == f"wle-ai-{run_id}":
                t.join(timeout)

    def _run(self, run_id: int, images: list[dict], session):
        st = self._state[run_id]
        try:
            remote = [i for i in images if not (i.get("local_path") and Path(i["local_path"]).exists())]
            urls = original_urls(session, [i["title"] for i in remote]) if remote else {}
            with tempfile.TemporaryDirectory(prefix="wle_ai_") as tmp:
                for img in images:
                    try:
                        local = img.get("local_path")
                        if local and Path(local).exists():
                            path = Path(local)
                        else:
                            url = urls.get(img["title"])
                            if not url:
                                raise RuntimeError("немає URL оригіналу")
                            path = Path(tmp) / f"{img['id']}{Path(url).suffix or '.jpg'}"
                            fetch_head(session, url, path)
                            time.sleep(PAUSE_S)
                        res = analyze_file(path)
                        res["classifiers"] = run_classifiers(path)
                        if not local:
                            path.unlink(missing_ok=True)
                        self.store.save_ai_check(run_id, img["id"], res)
                    except Exception as e:
                        self.store.save_ai_check(run_id, img["id"], {"level": "error", "signals": [],
                                                                     "error": str(e)[:100]})
                    st["done"] += 1
            st["status"] = "done"
        except Exception as e:
            st.update(status="error", message=str(e)[:150])
