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
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash").strip()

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


def parse_schedule_with_llm(image_url: str, date_str: str, grade: str) -> dict:
    if not LLM_API_KEY:
        raise RuntimeError("Не задан LLM_API_KEY в переменных окружения / GitHub Secrets")

    prompt = (
        f"Прочитай расписание уроков на картинке для {grade} класса на дату {date_str}. "
        "Верни ТОЛЬКО валидный JSON без markdown-блоков формата:\n"
        '{"found": true, "lessons": [{"period": 2, "time": "8:50-9:30", '
        '"subject": "География", "room": "48", "note": null}]}\n'
        'Если расписания для этого класса нет, верни {"found": false, "lessons": []}.'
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
    updated = now_iso
