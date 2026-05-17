import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests


GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"
TIMEOUT = 10

GROWTH_TERMS = {
    "growth",
    "funding",
    "valuation",
    "revenue",
    "profit",
    "enterprise",
    "adoption",
    "launch",
    "partnership",
    "expansion",
    "deal",
    "raise",
    "investment",
    "momentum",
    "demand",
    "leader",
}

RISK_TERMS = {
    "lawsuit",
    "risk",
    "risks",
    "regulation",
    "regulatory",
    "safety",
    "loss",
    "losses",
    "burn",
    "competition",
    "concern",
    "concerns",
    "controversy",
    "bubble",
    "overvalued",
    "avoid",
}


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def clean_text(value: Any) -> str:
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(value))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def request_json(url: str, *, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Any:
    response = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def three_months_ago_timestamp() -> int:
    return int((datetime.now(timezone.utc) - timedelta(days=92)).timestamp())


def fetch_hackernews(company: str) -> Dict[str, Any]:
    try:
        data = request_json(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={
                "query": company,
                "tags": "story",
                "hitsPerPage": 20,
                "numericFilters": f"created_at_i>{three_months_ago_timestamp()}",
            },
        )
        items = []
        for hit in data.get("hits", [])[:20]:
            title = clean_text(hit.get("title") or hit.get("story_title") or "Untitled Hacker News story")
            url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
            created_i = hit.get("created_at_i")
            created = ""
            if created_i:
                created = datetime.fromtimestamp(created_i, tz=timezone.utc).strftime("%Y-%m-%d")
            items.append(
                {
                    "source": "Hacker News",
                    "title": title,
                    "url": url,
                    "date": created or hit.get("created_at", "")[:10],
                    "points": hit.get("points", 0) or 0,
                    "comments": hit.get("num_comments", 0) or 0,
                    "text": f"{title} ({hit.get('points', 0) or 0} points, {hit.get('num_comments', 0) or 0} comments)",
                }
            )
        return {"name": "Hacker News", "items": items, "error": None}
    except Exception as exc:
        return {"name": "Hacker News", "items": [], "error": f"{type(exc).__name__}: {exc}"}


def fetch_reddit_investing(company: str) -> Dict[str, Any]:
    try:
        data = request_json(
            "https://www.reddit.com/r/investing/search.json",
            params={"q": company, "restrict_sr": 1, "sort": "new", "limit": 20, "t": "month"},
            headers={"User-Agent": "agent-investment-analyst/1.0"},
        )
        items = []
        for child in data.get("data", {}).get("children", [])[:20]:
            post = child.get("data", {})
            title = clean_text(post.get("title") or "Untitled Reddit post")
            body = clean_text(post.get("selftext"))
            permalink = post.get("permalink", "")
            url = f"https://www.reddit.com{permalink}" if permalink else post.get("url", "")
            created = post.get("created_utc")
            date = ""
            if created:
                date = datetime.fromtimestamp(created, tz=timezone.utc).strftime("%Y-%m-%d")
            text = title if not body else f"{title}. {body[:700]}"
            text += f" ({post.get('score', 0)} score, {post.get('num_comments', 0)} comments)"
            items.append(
                {
                    "source": "Reddit r/investing",
                    "title": title,
                    "url": url,
                    "date": date,
                    "score": post.get("score", 0),
                    "comments": post.get("num_comments", 0),
                    "text": text,
                }
            )
        return {"name": "Reddit r/investing", "items": items, "error": None}
    except Exception as exc:
        return {"name": "Reddit r/investing", "items": [], "error": f"{type(exc).__name__}: {exc}"}


def fetch_wikipedia(company: str) -> Dict[str, Any]:
    try:
        search_data = request_json(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": f"{company} funding valuation revenue investors",
                "format": "json",
                "srlimit": 5,
            },
            headers={"User-Agent": "agent-investment-analyst/1.0"},
        )
        items = []
        for row in search_data.get("query", {}).get("search", [])[:5]:
            title = row.get("title", "")
            summary = clean_text(row.get("snippet"))
            url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}" if title else "https://en.wikipedia.org/"
            if title:
                try:
                    summary_data = request_json(
                        f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(title)}",
                        headers={"User-Agent": "agent-investment-analyst/1.0"},
                    )
                    summary = clean_text(summary_data.get("extract")) or summary
                    url = summary_data.get("content_urls", {}).get("desktop", {}).get("page", url)
                except Exception:
                    pass
            items.append({"source": "Wikipedia", "title": title or "Wikipedia result", "url": url, "text": summary})
        return {"name": "Wikipedia", "items": items, "error": None}
    except Exception as exc:
        return {"name": "Wikipedia", "items": [], "error": f"{type(exc).__name__}: {exc}"}


def fetch_all(company: str) -> List[Dict[str, Any]]:
    fetchers = [fetch_hackernews, fetch_reddit_investing, fetch_wikipedia]
    results = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(fetcher, company) for fetcher in fetchers]
        for future in as_completed(futures):
            results.append(future.result())
    return results


def number_items(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    numbered = []
    item_id = 1
    for result in results:
        for item in result["items"]:
            row = dict(item)
            row["id"] = item_id
            numbered.append(row)
            item_id += 1
    return numbered


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def groq_brief(company: str, items: List[Dict[str, Any]], failures: List[str]) -> Optional[str]:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or not items:
        return None

    source_lines = "\n".join(
        f"[{item['id']}] {item['source']}: {item['title']} | {item.get('date', '')} | {item['url']} | {item['text'][:900]}"
        for item in items
    )
    prompt = f"""
Company: {company}

Investment research inputs:
{source_lines}

Failures:
{failures or "None"}

Write an investment-style brief from a VC/investor lens. Focus on growth signals,
red flags, recent momentum, investor sentiment, and a practical verdict.
Use only the supplied sources and cite source ids like [1].

Required headings exactly:
Growth Signals
Risk Factors
Momentum Score
Investor Sentiment
Verdict (Strong Buy/Watch/Avoid)

Momentum Score should be 0-100 with a one-sentence rationale.
Verdict must choose exactly one of: Strong Buy, Watch, Avoid.
"""
    try:
        response = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a VC/investor analyst. Be evidence-led, concise, and skeptical.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 1400,
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        failures.append(f"Groq API failed: {type(exc).__name__}: {exc}")
        return None


def term_count(text: str, terms: set) -> int:
    lowered = text.lower()
    return sum(1 for term in terms if re.search(rf"\b{re.escape(term)}\b", lowered))


def compact(text: str, limit: int = 180) -> str:
    text = clean_text(text)
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def fallback_brief(company: str, items: List[Dict[str, Any]], failures: List[str]) -> str:
    growth_items = []
    risk_items = []
    total_growth = 0
    total_risk = 0
    engagement = 0
    for item in items:
        growth = term_count(item["text"], GROWTH_TERMS)
        risk = term_count(item["text"], RISK_TERMS)
        total_growth += growth
        total_risk += risk
        engagement += int(item.get("points", 0) or 0) + int(item.get("score", 0) or 0) + int(item.get("comments", 0) or 0)
        if growth:
            growth_items.append((growth, item))
        if risk:
            risk_items.append((risk, item))

    signal_score = 50 + (total_growth - total_risk) * 8 + min(20, engagement // 25)
    momentum_score = max(0, min(100, signal_score))
    if momentum_score >= 70 and total_risk <= total_growth:
        verdict = "Strong Buy"
    elif momentum_score < 40 or total_risk > total_growth + 2:
        verdict = "Avoid"
    else:
        verdict = "Watch"

    lines = ["Growth Signals"]
    if growth_items:
        for _, item in sorted(growth_items, key=lambda row: row[0], reverse=True)[:5]:
            lines.append(f"- {compact(item['text'])} [{item['id']}]")
    else:
        lines.append("- No clear growth signals were detected in retrieved sources.")

    lines.extend(["", "Risk Factors"])
    if risk_items:
        for _, item in sorted(risk_items, key=lambda row: row[0], reverse=True)[:5]:
            lines.append(f"- {compact(item['text'])} [{item['id']}]")
    else:
        lines.append("- No clear red flags were detected in retrieved sources.")

    lines.extend(["", "Momentum Score"])
    lines.append(
        f"{momentum_score}/100. Score reflects growth-word frequency, risk-word frequency, and public engagement across Hacker News, Reddit, and Wikipedia."
    )

    lines.extend(["", "Investor Sentiment"])
    if items:
        lines.append(
            f"Investor sentiment is {verdict.lower()}-leaning based on {len(items)} retrieved item(s), "
            f"{total_growth} growth signal(s), {total_risk} risk signal(s), and engagement score {engagement}."
        )
    else:
        lines.append("Investor sentiment cannot be estimated because no sources were retrieved.")

    lines.extend(["", "Verdict (Strong Buy/Watch/Avoid)"])
    lines.append(verdict if items else "Watch")
    lines.append("This is a source-limited signal brief, not financial advice.")

    if failures:
        lines.append("")
        lines.extend(f"- {failure}" for failure in failures)

    return "\n".join(lines)


def main() -> None:
    configure_stdout()
    company = os.environ.get("TASK", "").strip()
    if not company:
        print(
            "Growth Signals\n"
            "- No TASK environment variable was provided.\n\n"
            "Risk Factors\n"
            "- No company was analyzed.\n\n"
            "Momentum Score\n"
            "0/100. No inputs available.\n\n"
            "Investor Sentiment\n"
            "Unknown.\n\n"
            "Verdict (Strong Buy/Watch/Avoid)\n"
            "Watch"
        )
        return

    results = fetch_all(company)
    items = number_items(results)
    failures = [f"{result['name']} failed: {result['error']}" for result in results if result.get("error")]
    report = groq_brief(company, items, failures) or fallback_brief(company, items, failures)
    print(report)


if __name__ == "__main__":
    main()
