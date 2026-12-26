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
    found: bool
    lessons: list[Lesson] = Field(default_factory=list)


def get_target_date(date_str: str | None) -> str:
    if date_str:
        return date_str
    return (datetime.now(TZ) + timedelta(days=1)).strftime("%Y-%m-%d")


def find_schedule_image_url(page_url: str, date_str: str) -> str | None:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ScheduleBot/1.0)"}
    resp = requests.get(page_url, headers=headers, timeout=30)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    candidates: list[tuple[int, str]] = []

    for img in soup.find_all("img"):
        src = (img.get("src") or img.get("data-src") or "").strip()
        if not src:
            continue
        full_url = urljoin(BASE_URL, src)
        lower = full_url.lower()
        ext = Path(urlparse(full_url).path).suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        if any(w in lower for w in SKIP_WORDS):
            continue

        score = 0
        if date_str.replace("-", ".") in full_url or date_str in full_url:
            score += 100
        if img.find_parent(
            class_=lambda c: c and any(k in str(c).lower() for k in ("pub", "content", "news"))
        ):
            score += 20
        candidates.append((score, full_url))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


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


def parse_schedule(image_bytes: bytes, mime_type: str, date_str: str, grade: str, image_url: str) -> dict:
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

    image_url = find_schedule_image_url(page_url, date_str)
    if not image_url:
        payload = {
            "date": date_str,
            "grade": args.grade,
            "found": False,
            "source_page": page_url,
            "source_image": None,
            "lessons": [],
            "updated_at": datetime.now(TZ).isoformat(),
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    headers = {"User-Agent": "Mozilla/5.0 (compatible; ScheduleBot/1.0)"}
    img_resp = requests.get(image_url, headers=headers, timeout=30)
    img_resp.raise_for_status()

    ext = Path(urlparse(image_url).path).suffix.lower()
    mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
    mime_type = img_resp.headers.get("Content-Type", "").split(";")[0].strip() or mime_map.get(ext, "image/jpeg")

    payload = parse_schedule(img_resp.content, mime_type, date_str, args.grade, image_url)
    payload["source_page"] = page_url
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
