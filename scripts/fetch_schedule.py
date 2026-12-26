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

BASE_URL = "https://20srv.uralschool.ru"
TZ_EKAT = timezone(timedelta(hours=5))
MAX_DAYS = 7

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def now_iso() -> str:
    return datetime.now(TZ_EKAT).isoformat()


def today_str() -> str:
    return datetime.now(TZ_EKAT).strftime("%Y-%m-%d")


def get_html(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=25)
    r.raise_for_status()
    return r.text


def find_pub_links(html: str, page_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = []
    seen = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if "/site/pub" in href or "pub?id=" in href:
            full = urljoin(page_url, href)
            if full.startswith(BASE_URL) and full not in seen:
                seen.add(full)
                links.append(full)
    return links


def find_schedule_image(article_html: str, article_url: str) -> str | None:
    soup = BeautifulSoup(article_html, "html.parser")
    fallback = None

    for img in soup.find_all("img"):
        src = (img.get("src") or img.get("data-src") or "").strip()
        if not src:
            continue
        full = urljoin(article_url, src)
        low = full.lower()

        if any(x in low for x in ("logo", "icon", "avatar", "svg", "/thumb/")):
            continue
        if "/big/" in low:
            return full
        if fallback is None:
            fallback = full

    return fallback


def download_data_url(image_url: str) -> str | None:
    try:
        r = requests.get(image_url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        mime = (r.headers.get("Content-Type") or "image/jpeg").split(";")[0].strip()
        if not mime.startswith("image/"):
            mime = "image/jpeg"
        b64 = base64.b64encode(r.content).decode("ascii")
        return f"data:{mime};base64,{b64}"
    except Exception as e:
        print(f"[warn] image download failed: {e}")
        return None


def ask_llm(base_url: str, api_key: str, model: str, image_ref: str, date_str: str, grade: str) -> dict:
    prompt = (
        f"Прочитай расписание для {grade} класса на {date_str}. "
        "Верни только JSON без markdown:\n"
        '{"found": true, "lessons": [{"period": 1, "time": "8:30-9:10", "subject": "...", "room": "...", "note": null}]}\n'
        'Если расписания нет: {"found": false, "lessons": []}.'
    )

    body = {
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

    r = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=body,
        timeout=90,
    )
    if r.status_code >= 400:
        print(f"[llm] HTTP {r.status_code}: {r.text[:600]}")
        r.raise_for_status()

    text = r.json()["choices"][0]["message"]["content"].strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    data = json.loads(text)

    lessons = []
    for item in data.get("lessons") or []:
        if isinstance(item, dict):
            lessons.append({
                "period": item.get("period"),
                "time": item.get("time"),
                "subject": str(item.get("subject") or "").strip(),
                "room": str(item["room"]).strip() if item.get("room") not in (None, "") else None,
                "note": str(item["note"]).strip() if item.get("note") not in (None, "") else None,
            })

    return {"found": bool(data.get("found", bool(lessons))), "lessons": lessons}


def fetch_day(date_str: str, grade: str, base_url: str, api_key: str, model: str) -> dict:
    day_url = f"{BASE_URL}/site/day-events?date={date_str}"
    updated = now_iso()

    pub_urls = []
    seen = set()
    for page in (day_url, BASE_URL):
        try:
            for u in find_pub_links(get_html(page), page):
                if u not in seen:
                    seen.add(u)
                    pub_urls.append(u)
        except Exception as e:
            print(f"[warn] page failed {page}: {e}")

    article_url = None
    image_url = None
    for u in pub_urls:
        try:
            img = find_schedule_image(get_html(u), u)
            if img:
                article_url = u
                image_url = img
                break
        except Exception:
            continue

    if not image_url:
        return {
            "date": date_str,
            "grade": grade,
            "source_image": None,
            "article_url": article_url,
            "found": False,
            "lessons": [],
            "error": "No schedule image found",
            "updated_at": updated,
            "source_page": day_url,
        }

    try:
        data_url = download_data_url(image_url)
        try:
            parsed = ask_llm(base_url, api_key, model, data_url or image_url, date_str, grade)
        except Exception:
            if not data_url:
                raise
            parsed = ask_llm(base_url, api_key, model, image_url, date_str, grade)

        return {
            "date": date_str,
            "grade": grade,
            "source_image": image_url,
            "article_url": article_url,
            "found": parsed["found"],
            "lessons": parsed["lessons"],
            "updated_at": updated,
            "source_page": article_url,
        }
    except Exception as e:
        return {
            "date": date_str,
            "grade": grade,
            "source_image": image_url,
            "article_url": article_url,
            "found": False,
            "lessons": [],
            "error": str(e),
            "updated_at": updated,
            "source_page": article_url or day_url,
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


def save_days(old_days: list[dict], new_days: list[dict], grade: str, path: Path) -> None:
    by_date = {d["date"]: d for d in old_days if d.get("date")}

    for entry in new_days:
        d = entry.get("date")
        if not d:
            continue
        prev = by_date.get(d)
        has_prev_lessons = bool(prev and prev.get("found") and prev.get("lessons"))
        has_new_lessons = bool(entry.get("found") and entry.get("lessons"))

        if has_prev_lessons and not has_new_lessons:
            by_date[d] = {**prev, "last_error": entry.get("error"), "checked_at": entry.get("updated_at")}
        else:
            by_date[d] = entry

    days = [by_date[k] for k in sorted(by_date.keys())][-MAX_DAYS:]
    latest = days[-1] if days else {}

    payload = {
        "date": latest.get("date"),
        "grade": grade,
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
    args = parser.parse_args()

    grade = (os.getenv("TARGET_GRADE") or os.getenv("SCHOOL_GRADE") or "10").strip()
    base_url = os.getenv("LLM_BASE_URL", "https://api.tundralabs.ru/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "gemini-3.8-flash").strip()
    target_date = os.getenv("SCHEDULE_DATE", "").strip() or today_str()

    dates = [target_date]
    if os.getenv("FETCH_NEXT_DAY", "").strip().lower() in ("1", "true", "yes"):
        nxt = datetime.strptime(target_date, "%Y-%m-%d") + timedelta(days=1)
        dates.append(nxt.strftime("%Y-%m-%d"))

    out_path = Path(args.out)
    old_days = load_days(out_path)
    fetched = [fetch_day(d, grade, base_url, api_key, model) for d in dates]
    save_days(old_days, fetched, grade, out_path)
    print(f"OK: {', '.join(dates)} -> {out_path}")


if __name__ == "__main__":
    main()
