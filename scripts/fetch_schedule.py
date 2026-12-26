import argparse
import base64
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

MAX_DAYS = 7
BASE_URL = "https://20srv.uralschool.ru"
TZ_EKAT = timezone(timedelta(hours=5))

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def now_iso() -> str:
    return datetime.now(TZ_EKAT).isoformat()


def today_str() -> str:
    return datetime.now(TZ_EKAT).strftime("%Y-%m-%d")


def fetch_html(url: str) -> str:
    resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=25)
    resp.raise_for_status()
    return resp.text


def extract_candidate_urls(html: str, page_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    scored: list[tuple[int, str]] = []
    seen = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("tel:"):
            continue
        full = urljoin(page_url, href)
        if not full.startswith(BASE_URL) or full in seen:
            continue
        seen.add(full)

        text = (a.get_text(" ", strip=True) or "").lower()
        lower = full.lower()
        score = 0
        if "/site/pub" in lower or "pub?id=" in lower:
            score += 40
        if "расписан" in text or "raspis" in lower or "урок" in text:
            score += 50
        if "замен" in text:
            score += 30
        if score > 0:
            scored.append((score, full))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [u for _, u in scored[:12]]


def extract_best_image(article_html: str, article_url: str) -> str | None:
    soup = BeautifulSoup(article_html, "html.parser")
    candidates: list[tuple[int, str]] = []

    for img in soup.find_all("img"):
        src = (img.get("src") or img.get("data-src") or "").strip()
        if not src:
            continue
        full = urljoin(article_url, src)
        lower = full.lower()
        if any(skip in lower for skip in ("logo", "icon", "avatar", "svg")):
            continue

        score = 0
        if "/big/" in lower or "/upload/" in lower:
            score += 50
        if "schedule" in lower or "raspis" in lower:
            score += 20
        try:
            w = int(img.get("width") or 0)
            h = int(img.get("height") or 0)
            score += min((w * h) // 10000, 100)
        except ValueError:
            pass
        candidates.append((score, full))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def image_to_data_url(image_url: str) -> str | None:
    try:
        resp = requests.get(image_url, headers=DEFAULT_HEADERS, timeout=30)
        resp.raise_for_status()
        ctype = (resp.headers.get("Content-Type") or "image/jpeg").split(";")[0].strip()
        if not ctype.startswith("image/"):
            ctype = "image/jpeg"
        b64 = base64.b64encode(resp.content).decode("ascii")
        return f"data:{ctype};base64,{b64}"
    except Exception as exc:
        print(f"[warn] не удалось скачать картинку {image_url}: {exc}")
        return None


def call_llm(base_url: str, api_key: str, model: str, image_ref: str, date_str: str, grade: str) -> dict:
    prompt = (
        f"Прочитай расписание уроков на картинке для {grade} класса на дату {date_str}. "
        "Верни ТОЛЬКО валидный JSON без markdown-блоков формата:\n"
        '{"found": true, "lessons": [{"period": 2, "time": "8:50-9:30", '
        '"subject": "География", "room": "48", "note": null}]}\n'
        'Если расписания для этого класса нет, верни {"found": false, "lessons": []}.'
    )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_ref}},
                ],
            }
        ],
    }

    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=90,
    )
    if resp.status_code >= 400:
        print(f"[llm error] HTTP {resp.status_code} model={model}: {resp.text[:800]}")
        resp.raise_for_status()

    content = resp.json()["choices"][0]["message"]["content"].strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE | re.DOTALL).strip()
    parsed = json.loads(content)

    lessons = parsed.get("lessons") if isinstance(parsed.get("lessons"), list) else []
    normalized = []
    for item in lessons:
        if not isinstance(item, dict):
            continue
        normalized.append(
            {
                "period": item.get("period"),
                "time": item.get("time"),
                "subject": str(item.get("subject") or "").strip(),
                "room": str(item.get("room")).strip() if item.get("room") not in (None, "") else None,
                "note": str(item.get("note")).strip() if item.get("note") not in (None, "") else None,
            }
        )

    return {
        "found": bool(parsed.get("found", bool(normalized))),
        "lessons": normalized,
    }


def parse_schedule_with_llm(image_url: str, date_str: str, grade: str, base_url: str, api_key: str, model: str) -> dict:
    if not api_key:
        raise RuntimeError("Не задан LLM_API_KEY")

    data_url = image_to_data_url(image_url)
    if data_url:
        try:
            return call_llm(base_url, api_key, model, data_url, date_str, grade)
        except Exception as exc:
            print(f"[warn] base64 запрос упал ({exc}), пробую прямой URL")

    return call_llm(base_url, api_key, model, image_url, date_str, grade)


def fetch_day_schedule(date_str: str, grade: str, base_url: str, api_key: str, model: str) -> dict:
    day_url = f"{BASE_URL}/site/day-events?date={date_str}"
    updated = now_iso()

    try:
        candidate_urls: list[str] = []
        seen_urls = set()

        for page in (BASE_URL, day_url):
            try:
                html = fetch_html(page)
            except Exception as exc:
                print(f"[warn] не открылась страница {page}: {exc}")
                continue
            for u in extract_candidate_urls(html, page):
                if u not in seen_urls:
                    seen_urls.add(u)
                    candidate_urls.append(u)

        chosen_article = None
        chosen_image = None
        for art_url in candidate_urls:
            try:
                art_html = fetch_html(art_url)
            except Exception:
                continue
            img_url = extract_best_image(art_html, art_url)
            if img_url:
                chosen_article = art_url
                chosen_image = img_url
                break

        if not chosen_image:
            print(f"[info] картинка не найдена для {date_str}")
            return {
                "date": date_str,
                "grade": grade,
                "source_image": None,
                "article_url": chosen_article,
                "found": False,
                "lessons": [],
                "error": "Картинка расписания не найдена",
                "updated_at": updated,
                "source_page": BASE_URL,
            }

        print(f"[info] {date_str}: нашёл картинку {chosen_image} ({chosen_article})")
        llm_data = parse_schedule_with_llm(chosen_image, date_str, grade, base_url, api_key, model)
        print(f"[info] {date_str}: found={llm_data['found']}, lessons={len(llm_data['lessons'])}")
        return {
            "date": date_str,
            "grade": grade,
            "source_image": chosen_image,
            "article_url": chosen_article,
            "found": llm_data["found"],
            "lessons": llm_data["lessons"],
            "updated_at": updated,
            "source_page": chosen_article or BASE_URL,
        }
    except Exception as exc:
        print(f"[error] {date_str}: {exc}")
        return {
            "date": date_str,
            "grade": grade,
            "source_image": None,
            "article_url": None,
            "found": False,
            "lessons": [],
            "error": str(exc),
            "updated_at": updated,
            "source_page": BASE_URL,
        }


def load_existing_days(path: Path) -> list[dict]:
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


def save_schedule(days: list[dict], grade: str, path: Path) -> None:
    by_date: dict[str, dict] = {}
    for entry in days:
        d = entry.get("date")
        if not d:
            continue
        prev = by_date.get(d)
        has_new = bool(entry.get("found") and entry.get("lessons"))
        has_prev = bool(prev and prev.get("found") and prev.get("lessons"))

        if has_prev and not has_new:
            by_date[d] = {
                **prev,
                "last_error": entry.get("error"),
                "checked_at": entry.get("updated_at"),
            }
        else:
            by_date[d] = entry

    merged = [by_date[k] for k in sorted(by_date.keys())][-MAX_DAYS:]
    latest = merged[-1] if merged else {}

    payload = {
        "date": latest.get("date"),
        "grade": grade,
        "source_image": latest.get("source_image"),
        "article_url": latest.get("article_url"),
        "found": latest.get("found", False),
        "lessons": latest.get("lessons", []),
        "updated_at": now_iso(),
        "source_page": latest.get("source_page"),
        "days": merged,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="schedule.json")
    args = parser.parse_args()
    out_path = Path(args.out)

    grade = (os.getenv("TARGET_GRADE") or os.getenv("SCHOOL_GRADE") or "10").strip()
    base_url = os.getenv("LLM_BASE_URL", "https://api.tundralabs.ru/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "gemini-3.8-flash").strip()

    target_date = os.getenv("SCHEDULE_DATE", "").strip() or today_str()
    existing_days = load_existing_days(out_path)

    dates_to_fetch = [target_date]
    if os.getenv("FETCH_NEXT_DAY", "").strip() in ("1", "true", "yes"):
        next_dt = datetime.strptime(target_date, "%Y-%m-%d") + timedelta(days=1)
        dates_to_fetch.append(next_dt.strftime("%Y-%m-%d"))

    fetched = [fetch_day_schedule(d, grade, base_url, api_key, model) for d in dates_to_fetch]
    save_schedule(existing_days + fetched, grade, out_path)
    print(f"Saved {len(dates_to_fetch)} day(s) into {out_path}: {', '.join(dates_to_fetch)}")


if __name__ == "__main__":
    main()
