import argparse
import base64
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup
from openai import OpenAI
from pydantic import BaseModel, Field

BASE_URL = "https://20srv.uralschool.ru"
TZ = ZoneInfo("Asia/Yekaterinburg")
SKIP_WORDS = ("logo", "banner", "gerb", "medal", "metrika", "gosuslugi", "336x280", "345.jpg")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MONTHS_RU = {
    1: "января",
    2: "февраля",
    3: "марта",
    4: "апреля",
    5: "мая",
    6: "июня",
    7: "июля",
    8: "августа",
    9: "сентября",
    10: "октября",
    11: "ноября",
    12: "декабря",
}
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ScheduleBot/1.0)"}


class Lesson(BaseModel):
    period: int | None = Field(default=None)
    time: str | None = Field(default=None)
    subject: str
    room: str | None = Field(default=None)
    note: str | None = Field(default=None)


class ScheduleOutput(BaseModel):
    date: str
    grade: str
    source_image: str
    article_url: str | None = Field(default=None)
    found: bool
    lessons: list[Lesson] = Field(default_factory=list)


def normalize_date_str(date_str: str) -> str:
    cleaned = re.sub(r"[./]", "-", date_str.strip())
    return cleaned


def get_target_date(date_str: str | None) -> str:
    if date_str:
        return normalize_date_str(date_str)
    return (datetime.now(TZ) + timedelta(days=1)).strftime("%Y-%m-%d")


def _is_image_url(url: str) -> bool:
    ext = Path(urlparse(url).path).suffix.lower()
    return ext in IMAGE_EXTS


def _collect_image_candidates(soup: BeautifulSoup, page_url: str, date_str: str) -> list[tuple[int, str]]:
    candidates: list[tuple[int, str]] = []
    seen: set[str] = set()

    def add_candidate(raw_url: str | None, base_score: int, from_link: bool = False) -> None:
        if not raw_url:
            return
        full_url = urljoin(page_url, raw_url.strip())
        if full_url in seen:
            return
        lower = full_url.lower()
        if not _is_image_url(full_url):
            return
        if any(w in lower for w in SKIP_WORDS):
            return

        score = base_score
        if "/thumb/" not in lower:
            score += 60
        if date_str.replace("-", ".") in full_url or date_str in full_url:
            score += 100
        if from_link:
            score += 40
        seen.add(full_url)
        candidates.append((score, full_url))

    for img in soup.find_all("img"):
        parent_score = 20 if img.find_parent(
            class_=lambda c: c and any(k in str(c).lower() for k in ("pub", "content", "news", "event", "article"))
        ) else 0

        parent_a = img.find_parent("a", href=True)
        if parent_a and _is_image_url(urljoin(page_url, parent_a["href"])):
            add_candidate(parent_a["href"], parent_score + 30, from_link=True)

        for attr in ("data-full", "data-original", "data-large", "data-src", "src"):
            val = img.get(attr)
            if val:
                bonus = 35 if attr != "src" else 0
                add_candidate(val, parent_score + bonus)

        srcset = (img.get("srcset") or "").strip()
        if srcset:
            for item in srcset.split(","):
                part = item.strip().split(" ")[0]
                if part:
                    add_candidate(part, parent_score + 25)

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates


def _find_article_urls(soup: BeautifulSoup, page_url: str, date_str: str) -> list[str]:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    ru_date = f"{dt.day} {MONTHS_RU[dt.month]}"
    dot_date = dt.strftime("%d.%m.%Y")
    urls: list[tuple[int, str]] = []
    seen: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("#") or href.startswith("javascript:"):
            continue
        full_url = urljoin(page_url, href)
        parsed = urlparse(full_url)
        if parsed.netloc and parsed.netloc != urlparse(BASE_URL).netloc:
            continue
        if "/site/day-events" in full_url or _is_image_url(full_url):
            continue

        text = " ".join(a.get_text(" ", strip=True).lower().split())
        score = 0
        if ru_date in text or dot_date in text or date_str in full_url:
            score += 100
        if any(k in full_url.lower() for k in ("event", "news", "post", "view", "item", "detail")):
            score += 25
        if a.find("img"):
            score += 20

        if score > 0 and full_url not in seen:
            seen.add(full_url)
            urls.append((score, full_url))

    urls.sort(key=lambda x: x[0], reverse=True)
    return [u for _, u in urls[:3]]


def find_schedule_image_url(page_url: str, date_str: str) -> tuple[str | None, str | None]:
    resp = requests.get(page_url, headers=HEADERS, timeout=30)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    article_urls = _find_article_urls(soup, page_url, date_str)

    for article_url in article_urls:
        try:
            art_resp = requests.get(article_url, headers=HEADERS, timeout=30)
            art_resp.raise_for_status()
        except requests.RequestException:
            continue
        art_soup = BeautifulSoup(art_resp.text, "html.parser")
        candidates = _collect_image_candidates(art_soup, article_url, date_str)
        if candidates:
            return candidates[0][1], article_url

    candidates = _collect_image_candidates(soup, page_url, date_str)
    if candidates:
        return candidates[0][1], None
    return None, None


def extract_json_object(raw_text: str) -> dict:
    text = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    else:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e != -1 and e > s:
            text = text[s : e + 1]
    return json.loads(text)


def parse_schedule(
    image_bytes: bytes,
    mime_type: str,
    date_str: str,
    grade: str,
    image_url: str,
    article_url: str | None,
) -> dict:
    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.getenv("LLM_BASE_URL", "https://api.tundralabs.ru/v1").rstrip("/"),
    )
    model = os.environ["LLM_MODEL"]
    b64 = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime_type};base64,{b64}"

    prompt = (
        f"На изображении школьное расписание/замены за {date_str}. "
        f"Извлеки расписание ТОЛЬКО для {grade} класса (включая подгруппы и замены). "
        "Внимательно различай похожие сокращения (например, Рус.яз и Физ-ра). "
        "Если класса нет, found=false и lessons=[]. "
        'Верни строго JSON: {"found": bool, "lessons": [{"period": int|null, "time": str|null, "subject": str, "room": str|null, "note": str|null}]}'
    )

    kwargs = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    }

    try:
        resp = client.chat.completions.create(**kwargs, response_format={"type": "json_object"})
    except Exception:
        resp = client.chat.completions.create(**kwargs)

    data = extract_json_object(resp.choices[0].message.content or "{}")
    out = ScheduleOutput(
        date=date_str,
        grade=grade,
        source_image=image_url,
        article_url=article_url,
        found=bool(data.get("found", False)),
        lessons=[Lesson.model_validate(x) for x in (data.get("lessons") or [])],
    ).model_dump()
    out["updated_at"] = datetime.now(TZ).isoformat()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=os.getenv("SCHEDULE_DATE", ""))
    parser.add_argument("--grade", default=os.getenv("TARGET_GRADE", "11"))
    parser.add_argument("--out", default="schedule.json")
    args = parser.parse_args()

    date_str = get_target_date(args.date or None)
    page_url = f"{BASE_URL}/site/day-events?date={date_str}"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    image_url, article_url = find_schedule_image_url(page_url, date_str)
    if not image_url:
        payload = {
            "date": date_str,
            "grade": args.grade,
            "found": False,
            "source_page": page_url,
            "article_url": article_url,
            "source_image": None,
            "lessons": [],
            "updated_at": datetime.now(TZ).isoformat(),
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    img_resp = requests.get(image_url, headers=HEADERS, timeout=30)
    img_resp.raise_for_status()

    ext = Path(urlparse(image_url).path).suffix.lower()
    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
    mime_type = img_resp.headers.get("Content-Type", "").split(";")[0].strip() or mime_map.get(ext, "image/jpeg")

    payload = parse_schedule(img_resp.content, mime_type, date_str, args.grade, image_url, article_url)
    payload["source_page"] = page_url
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
