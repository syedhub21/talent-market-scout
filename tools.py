from __future__ import annotations
import hashlib
import json
import os
import pathlib
import time
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

# Load .env from this file's own folder so runs work from any working directory.
load_dotenv(pathlib.Path(__file__).with_name(".env"), override=False)

CACHE = pathlib.Path(".cache")
CACHE.mkdir(exist_ok=True)
CALLS = CACHE / "calls.json"
MAX_CALLS = int(os.getenv("MAX_ADZUNA_CALLS", "250"))   # free tier: 25/min, 250/day
DEFAULT_COUNTRY = os.getenv("ADZUNA_COUNTRY", "in")
CCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "sg": "SGD",
       "de": "EUR", "fr": "EUR", "es": "EUR", "it": "EUR", "nl": "EUR", "at": "EUR",
       "be": "EUR", "ch": "CHF", "nz": "NZD", "za": "ZAR", "br": "BRL", "mx": "MXN",
       "pl": "PLN"}


def _used() -> int:
    return json.loads(CALLS.read_text())["n"] if CALLS.exists() else 0


def _bump() -> None:
    CALLS.write_text(json.dumps({"n": _used() + 1}))


def quota_left() -> int:
    return MAX_CALLS - _used()


def _norm(p: dict, country: str) -> dict:
    desc = p.get("description", "") or ""
    low = desc.lower()
    hourly = any(k in low for k in ("per hour", "/hour", "hourly", "an hour"))
    monthly = any(k in low for k in ("per month", "/month", "monthly"))
    return {
        "id": str(p.get("id", "")),
        "title": p.get("title", "") or "",
        "company": (p.get("company") or {}).get("display_name", "") or "",
        "location": (p.get("location") or {}).get("display_name", "") or "",
        "created": p.get("created", "") or "",
        "salary_min": p.get("salary_min"),
        "salary_max": p.get("salary_max"),
        "salary_period": "hourly" if hourly else ("monthly" if monthly else "yearly"),
        "currency": CCY.get(country, ""),
        "description": desc,
        "url": p.get("redirect_url", "") or "",
    }


@tool
def adzuna_search(what: str, where: str, days: int = 30, results: int = 50,
                  page: int = 1, country: str = DEFAULT_COUNTRY) -> str:
    """Search live Adzuna job postings.
    what: title keywords; where: location; days: recency window;
    results: max postings this call (<=50); page: 1..N - use different pages across
    calls to collect more postings; country: 2-letter market (in/us/gb/au/ca/sg/de/...).
    Returns a JSON list of normalised posting dicts."""
    key = hashlib.md5(f"{what}|{where}|{days}|{results}|{page}|{country}".encode()).hexdigest()
    f = CACHE / f"{key}.json"
    if f.exists():
        return f.read_text()
    if _used() >= MAX_CALLS:
        return json.dumps([])
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
    params = {
        "app_id": os.getenv("ADZUNA_APP_ID"),
        "app_key": os.getenv("ADZUNA_APP_KEY"),
        "what": what,
        "where": where,
        "results_per_page": min(results, 50),
        "max_days_old": days,
        "content-type": "application/json",
    }
    for attempt in range(4):
        try:
            _bump()
            r = requests.get(url, params=params, timeout=20)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            out = [_norm(p, country) for p in r.json().get("results", [])]
            f.write_text(json.dumps(out))
            return json.dumps(out)
        except requests.RequestException:
            if attempt == 3:
                return json.dumps([])
            time.sleep(2 ** attempt)
    return json.dumps([])


def dedupe(new: list, existing: list) -> list:
    seen_ids = {p.get("id") for p in existing if p.get("id")}
    seen = {(p.get("title", "").lower(), p.get("company", "").lower(),
             p.get("location", "").lower()) for p in existing}
    out = []
    for p in new:
        k = (p.get("title", "").lower(), p.get("company", "").lower(),
             p.get("location", "").lower())
        pid = p.get("id")
        if pid and pid in seen_ids:
            continue
        if k in seen:
            continue
        seen.add(k)
        if pid:
            seen_ids.add(pid)
        out.append(p)
    return out 