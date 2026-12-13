from __future__ import annotations
import re
import statistics
from collections import Counter
from datetime import datetime, timezone

ALIASES = {"postgres": "postgresql", "postgre": "postgresql", "js": "javascript",
           "ts": "typescript", "reactjs": "react", "react.js": "react", "nextjs": "next.js",
           "nodejs": "node.js", "node": "node.js", "ml": "machine learning",
           "golang": "go", "k8s": "kubernetes"}
LEXICON = ["python", "javascript", "typescript", "react", "next.js", "node.js", "sql",
           "postgresql", "mysql", "mongodb", "aws", "azure", "gcp", "docker", "kubernetes",
           "git", "java", "c++", "c#", "golang", "rust", "php", "excel", "tableau", "power bi",
           "pandas", "numpy", "machine learning", "nlp", "llm", "langchain", "tensorflow",
           "pytorch", "spark", "airflow", "dbt", "snowflake", "bigquery", "redis", "graphql",
           "fastapi", "django", "flask", "spring", ".net", "angular", "vue", "tailwind",
           "agile", "scrum", "communication", "leadership"]

# term -> canonical skill (aliases folded in so variants share one counter)
_TERMS: dict = {}
for _s in LEXICON:
    _TERMS[_s] = ALIASES.get(_s, _s)
for _a, _c in ALIASES.items():
    _TERMS[_a] = _c

# Word-boundary regexes per term. The lookbehind/lookahead stop partial hits:
#  - "." is excluded BEFORE the term so the "js"/"ts" aliases cannot match inside
#    "node.js"/"next.js" (which previously inflated the JavaScript count);
#  - bare "Go" (language) is intentionally absent: "go" collides with "go-to-market",
#    "go live", etc. The language is matched via "golang" (see ALIASES).
_RES = [(re.compile(rf"(?<![a-z0-9+#.]){re.escape(t)}(?![a-z0-9+#.])"), c)
        for t, c in _TERMS.items()]
_RES.append((re.compile(r"(?<![a-z0-9+#])(asp\.net|\.net)(?![a-z0-9+#.])"), ".net"))


def extract_skills(text: str) -> set:
    t = text.lower()
    return {c for rx, c in _RES if rx.search(t)}


def annual_mid(p: dict):
    lo, hi = p.get("salary_min"), p.get("salary_max")
    if lo is None and hi is None:
        return None
    lo = lo if lo is not None else hi
    hi = hi if hi is not None else lo
    mult = {"hourly": 2080, "monthly": 12}.get(p.get("salary_period", "yearly"), 1)
    return ((lo + hi) / 2) * mult


def partial_stats(postings: list) -> dict:
    mids, skills, employers = [], Counter(), Counter()
    recent = disclose = 0
    now = datetime.now(timezone.utc)
    for p in postings:
        m = annual_mid(p)
        if m:
            mids.append(m)
            disclose += 1
        skills.update(extract_skills((p.get("description", "") or "") + " " + (p.get("title", "") or "")))
        if p.get("company"):
            employers[p["company"]] += 1
        try:
            created = datetime.fromisoformat(p["created"].replace("Z", "+00:00"))
            if (now - created).days <= 30:
                recent += 1
        except Exception:
            pass
    return {"n": len(postings), "disclose_n": disclose, "recent_n": recent,
            "mids": mids, "skills": dict(skills), "employers": dict(employers)}


def merge_stats(parts: list) -> dict:
    n = sum(p["n"] for p in parts)
    disc = sum(p["disclose_n"] for p in parts)
    recent = sum(p["recent_n"] for p in parts)
    mids = sorted(m for p in parts for m in p["mids"])
    skills, employers = Counter(), Counter()
    for p in parts:
        skills.update(p["skills"])
        employers.update(p["employers"])

    def q(f):
        if not mids:
            return None
        i = min(len(mids) - 1, int(f * (len(mids) - 1)))
        return mids[i]

    return {"n": n, "disclose_n": disc, "recent_n": recent,
            "median": statistics.median(mids) if mids else None,
            "p25": q(0.25), "p75": q(0.75),
            "disclose_share": round(disc / n, 2) if n else 0.0,
            "skills": dict(skills.most_common(10)),
            "employers": dict(employers.most_common(5))}


def confidence(n: int) -> str:
    return "High" if n >= 30 else ("Medium" if n >= 10 else "Low") 