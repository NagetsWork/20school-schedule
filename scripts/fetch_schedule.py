import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

OUT_PATH = Path("schedule.json")
MAX_DAYS = 7  # сколько последних дней хранить в карусели

BASE_URL = "https://20srv.uralschool.ru"
TZ_EKAT = timezone(timedelta(hours=5))  # Екатеринбург / Серов (+05:00)

GRADE = os.getenv("SCHOOL_GRADE", "10").strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.tundralabs.ru/v1").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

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


def extract_article_urls(day_html: str, day_url: str) -> list[str]:
    soup = BeautifulSoup(day_html, "html.parser")
    urls: list[str] = []
    seen = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if "/site/pub" in href or "pub?id=" in href:
            full = urljoin(day_url, href)
            if full not in seen:
                seen.add(full)
                urls.append(full)
    return urls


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


def parse_schedule_with_llm(image_url: str, date_str: str, grade: str) -> dict:
    if not LLM_API_KEY:
        raise RuntimeError("Не задан LLM_API_KEY в переменных окружения / GitHub Secrets")

    prompt = (
        f"Прочитай расписание уроков на картинке для {grade} класса на дату {date_str}. "
        "Верни ТОЛЬКО валидный JSON без markdown-блоков формата:\n"
        '{"found": true, "lessons": [{"period": 2, "time": "8:50-9:30", '
        '"subject": "География", "room": "48", "note": null}]}\n'
        "Если расписания для этого класса нет, верни {\"found\": false, \"lessons\": []}."
    )

    payload = {
        "model": LLM_MODEL,
        "temperature": 0.1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
    }

    resp = requests.post(
        f"{LLM_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=90,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()

    # Убираем ```json ... ``` если модель всё же обернула ответ
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE | re.DOTALL).strip()
    parsed = json.loads(content)

    lessons = parsed.get("lessons") if isinstance(parsed.get("lessons"), list) else []
    normalized_lessons = []
    for item in lessons:
        if not isinstance(item, dict):
            continue
        normalized_lessons.append(
            {
                "period": item.get("period"),
                "time": item.get("time"),
                "subject": str(item.get("subject") or "").strip(),
                "room": str(item.get("room")).strip() if item.get("room") not in (None, "") else None,
                "note": str(item.get("note")).strip() if item.get("note") not in (None, "") else None,
            }
        )

    return {
        "found": bool(parsed.get("found", bool(normalized_lessons))),
        "lessons": normalized_lessons,
    }


def fetch_day_schedule(date_str: str, grade: str) -> dict:
    day_url = f"{BASE_URL}/site/day-events?date={date_str}"
    updated = now_iso()

    try:
        day_html = fetch_html(day_url)
        article_urls = extract_article_urls(day_html, day_url)

        chosen_article = None
        chosen_image = None
        for art_url in article_urls:
            art_html = fetch_html(art_url)
            img_url = extract_best_image(art_html, art_url)
            if img_url:
                chosen_article = art_url
                chosen_image = img_url
                break

        if not chosen_image:
            return {
                "date": date_str,
                "grade": grade,
                "source_image": None,
                "article_url": chosen_article,
                "found": False,
                "lessons": [],
                "updated_at": updated,
                "source_page": day_url,
            }

        llm_data = parse_schedule_with_llm(chosen_image, date_str, grade)
        return {
            "date": date_str,
            "grade": grade,
            "source_image": chosen_image,
            "article_url": chosen_article,
            "found": llm_data["found"],
            "lessons": llm_data["lessons"],
            "updated_at": updated,
            "source_page": day_url,
        }
    except Exception as exc:
        return {
            "date": date_str,
            "grade": grade,
            "source_image": None,
            "article_url": None,
            "found": False,
            "lessons": [],
            "error": str(exc),
            "updated_at": updated,
            "source_page": day_url,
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
        # Миграция со старого однодневного формата
        return [raw]
    return []


def save_schedule(days: list[dict], grade: str, path: Path = OUT_PATH) -> None:
    by_date: dict[str, dict] = {}
    for entry in days:
        d = entry.get("date")
        if d:
            by_date[d] = entry

    merged = [by_date[k] for k in sorted(by_date.keys())]
    merged = merged[-MAX_DAYS:]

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

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    target_date = os.getenv("SCHEDULE_DATE", "").strip() or today_str()
    existing_days = load_existing_days(OUT_PATH)

    # Собираем расписание за целевую дату (и при желании за следующий день, если задан FETCH_NEXT_DAY=1)
    dates_to_fetch = [target_date]
    if os.getenv("FETCH_NEXT_DAY", "").strip() in ("1", "true", "yes"):
        next_dt = datetime.strptime(target_date, "%Y-%m-%d") + timedelta(days=1)
        dates_to_fetch.append(next_dt.strftime("%Y-%m-%d"))

    fetched = [fetch_day_schedule(d, GRADE) for d in dates_to_fetch]
    save_schedule(existing_days + fetched, GRADE, OUT_PATH)
    print(f"Saved {len(dates_to_fetch)} day(s) into {OUT_PATH}: {', '.join(dates_to_fetch)}")


if __name__ == "__main__":
    main()
