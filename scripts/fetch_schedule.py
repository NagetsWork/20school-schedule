import argparse
import base64
import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://20srv.uralschool.ru"
TZ_EKAT = timezone(timedelta(hours=5))
MAX_DAYS = 7
CACHE_VERSION = "v4_fullimg"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}

BLOCKED_PARTS = (
    "logo",
    "icon",
    "avatar",
    "svg",
    "referer",
    "banner",
    "schoolmsk.ru",
    "counter",
    "yandex",
    "metrika",
    "mc.yandex",
    "liveinternet",
)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")

COLUMN_RANGES = {
    "5": (0.065, 0.305),
    "6": (0.305, 0.555),
    "7": (0.140, 0.520),
    "8": (0.520, 0.995),
    "9": (0.640, 0.855),
    "10": (0.815, 0.955),
    "11": (0.865, 0.998),
}


def now_iso() -> str:
    return datetime.now(TZ_EKAT).isoformat()


def today_str() -> str:
    return datetime.now(TZ_EKAT).strftime("%Y-%m-%d")


def get_html(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=12)
    r.raise_for_status()
    return r.text


def find_pub_links(html: str, page_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = []
    seen = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        full = urljoin(page_url, href)
        if not full.startswith(BASE_URL) or full in seen:
            continue
        low = full.lower()
        text = (a.get_text(" ", strip=True) or "").lower()
        if "/site/pub" in low or "pub?id=" in low or "расписан" in text or "замен" in text:
            seen.add(full)
            links.append(full)
    return links


def is_blocked_url(low: str) -> bool:
    return any(bad in low for bad in BLOCKED_PARTS)


def find_schedule_images(article_html: str, article_url: str) -> list[str]:
    soup = BeautifulSoup(article_html, "html.parser")
    found: list[str] = []
    seen = set()

    def add_candidate(raw_url: str) -> None:
        if not raw_url:
            return
        full = urljoin(article_url, raw_url.strip())
        low = full.lower()
        if is_blocked_url(low):
            return
        if "/upload/" not in low and not low.endswith(IMAGE_EXTS):
            return
        if full not in seen:
            seen.add(full)
            found.append(full)

    for a in soup.find_all("a", href=True):
        href = a["href"].strip().lower()
        if "/upload/" in href or href.endswith(IMAGE_EXTS):
            add_candidate(a["href"])

    for img in soup.find_all("img"):
        for attr in ("data-original", "data-src", "src"):
            val = img.get(attr)
            if val:
                add_candidate(val)

    non_thumb = [u for u in found if "/thumb/" not in u.lower()]
    candidates = non_thumb if non_thumb else found
    candidates.sort(key=lambda u: (0 if "/big/" in u.lower() else (2 if "/thumb/" in u.lower() else 1)))
    return candidates


def download_image_bytes(image_url: str) -> tuple[bytes | None, str]:
    try:
        r = requests.get(image_url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        mime = (r.headers.get("Content-Type") or "image/jpeg").split(";")[0].strip()
        if not mime.startswith("image/"):
            mime = "image/jpeg"
        return r.content, mime
    except Exception as e:
        print(f"[warn] image download failed ({image_url}): {e}")
        return None, "image/jpeg"


def prepare_image_for_llm(image_bytes: bytes, mime: str, grade: str, date_str: str) -> tuple[bytes, str]:
    """По умолчанию отправляем всю таблицу целиком (с мягким сжатием), чтобы не ломать будни/субботу."""
    use_crop = os.getenv("USE_CROP", "0").strip().lower() in ("1", "true", "yes")
    if use_crop:
        return build_composite_crop(image_bytes, grade, date_str)

    try:
        from PIL import Image

        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        max_w = int(os.getenv("MAX_IMAGE_WIDTH", "1800") or "1800")
        if w > max_w:
            new_h = max(1, int(h * (max_w / w)))
            img = img.resize((max_w, new_h), Image.Resampling.LANCZOS)

        buf = BytesIO()
        img.save(buf, format="JPEG", quality=88, optimize=True)
        return buf.getvalue(), "image/jpeg"
    except Exception as e:
        print(f"[warn] image resize failed, using raw bytes: {e}")
        return image_bytes, mime


def build_composite_crop(image_bytes: bytes, grade: str, date_str: str) -> tuple[bytes, str]:
    try:
        from PIL import Image, ImageDraw

        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        if w < 900 or h < 400:
            return image_bytes, "image/jpeg"

        g = re.sub(r"[^0-9]", "", grade) or "10"
        default_x0, default_x1 = COLUMN_RANGES.get(g, (0.815, 0.955))

        env_x0 = os.getenv("CROP_X0", "").strip()
        env_x1 = os.getenv("CROP_X1", "").strip()
        x0_frac = float(env_x0) if env_x0 else default_x0
        x1_frac = float(env_x1) if env_x1 else default_x1

        bells_right = max(1, int(w * 0.075))
        col_left = max(0, min(w - 1, int(w * x0_frac)))
        col_right = max(col_left + 1, min(w, int(w * x1_frac)))

        bells_crop = img.crop((0, 0, bells_right, h))
        col_crop = img.crop((col_left, 0, col_right, h))

        gap = 8
        canvas = Image.new("RGB", (bells_crop.width + gap + col_crop.width, h), (30, 30, 30))
        canvas.paste(bells_crop, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([bells_crop.width, 0, bells_crop.width + gap - 1, h], fill=(220, 60, 60))
        canvas.paste(col_crop, (bells_crop.width + gap, 0))

        buf = BytesIO()
        canvas.save(buf, format="JPEG", quality=92)
        cropped_bytes = buf.getvalue()

        if os.getenv("DEBUG_CROP", "").strip().lower() in ("1", "true", "yes"):
            debug_path = Path(f"debug_crop_{date_str}_{g}.jpg")
            debug_path.write_bytes(cropped_bytes)
            print(f"[debug] saved {debug_path} (orig={w}x{h}, crop={canvas.size})")

        return cropped_bytes, "image/jpeg"
    except Exception as e:
        print(f"[warn] crop failed, using original: {e}")
        return image_bytes, "image/jpeg"


def load_cache(cache_path: Path) -> dict:
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_cache(cache_path: Path, cache: dict) -> None:
    if len(cache) > 500:
        keys = list(cache.keys())[-500:]
        cache = {k: cache[k] for k in keys}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _is_french_item(item: dict) -> bool:
    subj = (item.get("subject") or "").strip().lower()
    room = str(item.get("room") or "").strip().lower()
    return (
        subj in ("фр", "фр.", "франц", "французский", "французский язык")
        or subj.startswith("фр")
        or room in ("37", "фр.37", "фр 37", "гр.37")
    )


def _is_english_dist_item(item: dict) -> bool:
    subj = (item.get("subject") or "").strip().lower()
    note = str(item.get("note") or "").strip().lower()
    room = str(item.get("room") or "").strip().lower()
    return "англ" in subj and ("(д)" in subj or "дистант" in subj or note == "д" or "дистант" in room)


def normalize_lessons(lessons: list[dict], grade: str) -> list[dict]:
    g = re.sub(r"[^0-9]", "", grade or "")
    out: list[dict] = []

    for item in lessons:
        subj = (item.get("subject") or "").strip()
        room = str(item["room"]).strip() if item.get("room") not in (None, "") else None
        note = str(item["note"]).strip() if item.get("note") not in (None, "") else None
        low = subj.lower()

        if _is_english_dist_item(item):
            out.append({
                "period": item.get("period"),
                "time": item.get("time"),
                "subject": "Английский",
                "room": "дистант",
                "note": "д",
            })
            continue

        if _is_french_item(item):
            out.append({
                "period": item.get("period"),
                "time": item.get("time"),
                "subject": "Французский",
                "room": room or ("37" if g == "10" else None),
                "note": note,
            })
            continue

        if ("англ" in low and ("фр" in low or "франц" in low)) or ("/" in subj and "фр" in low):
            out.append({
                "period": item.get("period"),
                "time": item.get("time"),
                "subject": "Английский",
                "room": "дистант",
                "note": "д",
            })
            out.append({
                "period": item.get("period"),
                "time": item.get("time"),
                "subject": "Французский",
                "room": "37" if g == "10" else room,
                "note": note,
            })
            continue

        out.append({
            "period": item.get("period"),
            "time": item.get("time"),
            "subject": subj,
            "room": room,
            "note": note,
        })
                        "lessons": lessons,
                        "updated_at": updated,
                        "source_page": u,
                    }
                last_error = "Cached empty result"
                continue

            if not api_key:
                last_error = "Missing LLM_API_KEY"
                continue

            b64 = base64.b64encode(prepared_bytes).decode("ascii")
            data_url = f"data:{prepared_mime};base64,{b64}"
            parsed = ask_llm(base_url, api_key, model, data_url, date_str, grade)

            cache[cache_key] = {
                "found": bool(parsed["found"] and parsed["lessons"]),
                "lessons": parsed["lessons"],
                "updated_at": updated,
            }

            if parsed["found"] and parsed["lessons"]:
                return {
                    "date": date_str,
                    "grade": grade,
                    "source_image": img,
                    "image_sha256": sha,
                    "article_url": u,
                    "found": True,
                    "from_main_fallback": used_main_fallback,
                    "lessons": parsed["lessons"],
                    "updated_at": updated,
                    "source_page": u,
                }
            last_error = "LLM returned found=false"
        except Exception as e:
            last_error = str(e)
            continue

    return {
        "date": date_str,
        "grade": grade,
        "source_image": last_image,
        "article_url": last_article,
        "found": False,
        "from_main_fallback": used_main_fallback,
        "lessons": [],
        "error": last_error,
        "updated_at": updated,
        "source_page": last_article or day_url,
    }


def load_days(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(raw.get("days"), list):
        return [d for d in raw["days"] if isinstance(d, dict) and d.get("date")]
    if raw.get("date"):
        return [raw]
    return []


def weekday_ru(date_str: str) -> str:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    names = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
    return names[dt.weekday()]


def build_seven_day_window(anchor_date_str: str, grade: str, existing_by_date: dict[str, dict]) -> list[dict]:
    """Формирует ровное окно из 7 дней вперёд (anchor .. anchor + 6), добивая пустые дни при необходимости."""
    anchor = datetime.strptime(anchor_date_str, "%Y-%m-%d")
    window: list[dict] = []

    for offset in range(MAX_DAYS):
        d_str = (anchor + timedelta(days=offset)).strftime("%Y-%m-%d")
        entry = existing_by_date.get(d_str)
        if entry:
            window.append({**entry, "weekday": entry.get("weekday") or weekday_ru(d_str)})
        else:
            window.append({
                "date": d_str,
                "weekday": weekday_ru(d_str),
                "grade": grade,
                "source_image": None,
                "article_url": None,
                "found": False,
                "from_main_fallback": False,
                "lessons": [],
                "updated_at": now_iso(),
                "source_page": f"{BASE_URL}/site/day-events?date={d_str}",
            })

    return window


def save_days(
    old_days: list[dict],
    new_days: list[dict],
    grade: str,
    path: Path,
    anchor_date: str,
) -> None:
    by_date = {d["date"]: d for d in old_days if d.get("date")}
for entry in new_days:
        d = entry.get("date")
        if not d:
            continue
        prev = by_date.get(d)
        has_prev_lessons = bool(prev and prev.get("found") and prev.get("lessons"))
        has_new_lessons = bool(entry.get("found") and entry.get("lessons"))

        if has_prev_lessons and not has_new_lessons:
            by_date[d] = {
                **prev,
                "weekday": prev.get("weekday") or weekday_ru(d),
                "last_error": entry.get("error"),
                "checked_at": entry.get("updated_at"),
            }
        else:
            by_date[d] = {**entry, "weekday": entry.get("weekday") or weekday_ru(d)}

    days = build_seven_day_window(anchor_date, grade, by_date)
    latest = by_date.get(anchor_date) or (days[0] if days else {})

    payload = {
        "date": anchor_date,
        "grade": grade,
        "window_days": MAX_DAYS,
        "source_image": latest.get("source_image"),
        "article_url": latest.get("article_url"),
        "found": latest.get("found", False),
        "lessons": latest.get("lessons", []),
        "updated_at": now_iso(),
        "source_page": latest.get("source_page"),
        "days": days,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="schedule.json")
    parser.add_argument("--cache", default="vision_cache.json")
    args = parser.parse_args()

    grade = (os.getenv("TARGET_GRADE") or os.getenv("SCHOOL_GRADE") or "10").strip()
    base_url = os.getenv("LLM_BASE_URL", "https://api.tundralabs.ru/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "gemini-3.8-flash").strip()
    target_date = os.getenv("SCHEDULE_DATE", "").strip() or today_str()
    force_refresh = os.getenv("FORCE_REFRESH", "").strip().lower() in ("1", "true", "yes")

    days_ahead_env = os.getenv("FETCH_DAYS_AHEAD", "").strip()
    if days_ahead_env != "":
        days_ahead = max(0, min(MAX_DAYS - 1, int(days_ahead_env)))
    elif os.getenv("FETCH_NEXT_DAY", "").strip().lower() in ("1", "true", "yes"):
        days_ahead = 1
    else:
        days_ahead = MAX_DAYS - 1

    base_dt = datetime.strptime(target_date, "%Y-%m-%d")
    dates = [(base_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days_ahead + 1)]

    out_path = Path(args.out)
    cache_path = Path(args.cache)

    old_days = load_days(out_path)
    cache = load_cache(cache_path)

    fetched = [fetch_day(d, grade, base_url, api_key, model, cache, force_refresh=force_refresh) for d in dates]

    save_days(old_days, fetched, grade, out_path, anchor_date=target_date)
    save_cache(cache_path, cache)
    print(f"OK: {', '.join(dates)} -> {out_path} (window={MAX_DAYS} days, cache={cache_path})")


if __name__ == "__main__":
    main()