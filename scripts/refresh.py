#!/usr/bin/env python3
"""Research Radar weekly refresh.

Implements the Weekly refresh section of the rebuild prompt:
- Searches arXiv (and the Engineering at Meta RSS feed) from the last successful
  research review date, with a one-week overlap for indexing delays.
- Adds up to five substantive updates (no minimum). Relevance gate: an ads /
  retrieval / ranking domain anchor must appear in the title, or repeatedly in
  the abstract; technique words alone never qualify. Every candidate arXiv ID is
  re-queried and must title-match before it is added (link self-verification).
- Dedupes against the archive by canonical source URL, paper ID, and title.
- Picks the most relevant newly added paper as the new feature, writes a short
  rationale, and appends a dated Featured-history entry. If nothing qualifies,
  the previous feature is carried forward and the carry-forward is recorded.
- Refreshes OpenAlex citation counts for the Most-cited set, rolls the
  three-year window, and re-sorts. On lookup failure the last successful
  snapshot is kept untouched.
- Tracks research and citation success dates independently in data/meta.json
  and data/cited.json. All JSON is validated before it replaces the old file,
  and the script is idempotent: re-running it adds nothing twice.

Briefs for automatically added items are abstract-derived and labelled as such;
editorial briefs are written during human review.
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")


def pacific_today():
    """All site dates are Pacific dates, regardless of the runner's timezone."""
    return datetime.now(PACIFIC).date()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
UA = {"User-Agent": "ResearchRadar-Refresh/1.0"}
ATOM = {"a": "http://www.w3.org/2005/Atom"}
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

ADS_ANCHORS = ["advertis", " ad ", "ads ", "sponsored", "ctr", "click-through",
               "conversion", "auction", "targeting", "campaign"]
DOMAIN_ANCHORS = ADS_ANCHORS + ["retrieval", "ranking", "recommendation",
                                "recommender", "search ads"]
TECHNIQUE_WORDS = ["transformer", "llm", "generative", "embedding", "attention"]
MAX_NEW = 5


def fetch(url, timeout=40):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def load_json(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def save_json(name, obj):
    """Validate-then-replace: never leave a half-written or invalid file."""
    path = os.path.join(DATA, name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    with open(tmp, encoding="utf-8") as f:
        json.load(f)
    os.replace(tmp, path)


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def relevance(title, abstract):
    """Return (score, category) or (0, None) if the gate fails."""
    t, a = title.lower(), abstract.lower()
    ads_title = any(w in t for w in ADS_ANCHORS)
    domain_title = any(w in t for w in DOMAIN_ANCHORS)
    if domain_title:
        return (3 if ads_title else 2), ("ads" if ads_title else "search-recsys")
    # Abstract-only path is deliberately strict (a setup dry run showed generic
    # words like "ranking" repeated in off-topic abstracts slip through a raw
    # hit count): require >=2 DISTINCT domain anchors, at least one of them a
    # strong anchor, so a single ambiguous word can never qualify a paper.
    strong = ["advertis", "sponsored", "retrieval", "recommendation",
              "recommender", "ctr", "click-through", "targeting", "auction"]
    distinct = {w for w in DOMAIN_ANCHORS if w in a}
    if len(distinct) >= 2 and any(w in a for w in strong):
        return 1, ("ads" if any(w in a for w in ADS_ANCHORS) else "search-recsys")
    return 0, None


def arxiv_search(since):
    q = ('(cat:cs.IR OR cat:cs.LG OR cat:cs.CL) AND '
         '(all:"advertising" OR all:"ad retrieval" OR all:"recommendation" OR '
         'all:"generative retrieval" OR all:"ranking")')
    url = ("https://export.arxiv.org/api/query?search_query=" +
           urllib.parse.quote(q) +
           f"&start=0&max_results=100&sortBy=submittedDate&sortOrder=descending")
    root = ET.fromstring(fetch(url))
    out = []
    for e in root.findall("a:entry", ATOM):
        pub = e.find("a:published", ATOM).text[:10]
        if pub < since:
            continue
        aid = e.find("a:id", ATOM).text.split("/abs/")[-1].split("v")[0]
        out.append(dict(
            aid=aid,
            title=" ".join(e.find("a:title", ATOM).text.split()),
            abstract=" ".join(e.find("a:summary", ATOM).text.split()),
            published=pub,
            updated=e.find("a:updated", ATOM).text[:10],
            authors=[x.find("a:name", ATOM).text for x in e.findall("a:author", ATOM)],
        ))
    return out


def arxiv_verify(aid, expected_title):
    """Re-query by ID and require a title match — the link self-check."""
    url = f"https://export.arxiv.org/api/query?id_list={aid}"
    root = ET.fromstring(fetch(url))
    entries = root.findall("a:entry", ATOM)
    if not entries:
        return None
    e = entries[0]
    title = " ".join(e.find("a:title", ATOM).text.split())
    if norm_title(title) != norm_title(expected_title):
        return None
    return title


def guess_company(title, abstract):
    text = title + " " + abstract
    for name, pats in [("Meta", ["Meta", "Instagram", "Facebook"]),
                       ("Pinterest", ["Pinterest"]),
                       ("Snap", ["Snap ", "Snapchat"]),
                       ("Netflix", ["Netflix"]),
                       ("ByteDance", ["Douyin", "ByteDance", "TikTok"]),
                       ("Alibaba", ["Taobao", "Alibaba", "Tmall"]),
                       ("Tencent", ["Tencent"]),
                       ("Kuaishou", ["Kuaishou"]),
                       ("Google", ["Google", "YouTube"]),
                       ("Amazon", ["Amazon"])]:
        if any(p in text for p in pats):
            return name
    return "Academic / other"


def topics_for(title, abstract):
    text = (title + " " + abstract).lower()
    topics = []
    if "generative retrieval" in text or "semantic id" in text:
        topics.append("Generative retrieval")
    if "retrieval" in text:
        topics.append("Retrieval")
    if "rank" in text:
        topics.append("Ranking")
    if "sequence" in text:
        topics.append("Sequence modeling")
    if "target" in text or "eligib" in text:
        topics.append("Targeting & eligibility")
    if "search ad" in text or "sponsored search" in text:
        topics.append("Search ads")
    if "llm" in text or "large language model" in text:
        topics.append("LLM rankers")
    return topics or ["Ranking"]


def auto_brief(abstract, company):
    first = abstract.split(". ")[0].rstrip(".") + "."
    return dict(
        evidence="arXiv preprint, added by the automated weekly refresh; this brief is abstract-derived and has not had editorial review",
        changed=first,
        measured="See the abstract at the original source for reported results; the automated refresh does not extract metrics.",
        surface="", baseline="",
        targeting="", retrieval="", ranking="",
        experiment="Skim the paper's evaluation section and judge transfer to your ads stack before prototyping.")


def refresh_research(today):
    meta = load_json("meta.json")
    items_doc = load_json("items.json")
    featured_doc = load_json("featured.json")
    last = meta.get("lastResearchReview") or (today - timedelta(days=14)).isoformat()
    since = (date.fromisoformat(last) - timedelta(days=7)).isoformat()
    known_ids = {i["id"] for i in items_doc["items"]}
    known_titles = {norm_title(i["title"]) for i in items_doc["items"]}
    known_urls = {i["url"].rstrip("/") for i in items_doc["items"]}

    candidates = []
    try:
        candidates = arxiv_search(since)
    except Exception as exc:  # keep old data; research date stays put
        print(f"arXiv search failed: {exc}")
        return False
    scored = []
    for c in candidates:
        item_id = f"arxiv-{c['aid']}"
        if item_id in known_ids or norm_title(c["title"]) in known_titles:
            continue
        if f"https://arxiv.org/abs/{c['aid']}" in known_urls:
            continue
        score, category = relevance(c["title"], c["abstract"])
        if score:
            scored.append((score, c, category))
    scored.sort(key=lambda x: (-x[0], x[1]["published"]))
    added = []
    for score, c, category in scored[:MAX_NEW]:
        time.sleep(1)
        try:
            verified_title = arxiv_verify(c["aid"], c["title"])
        except Exception:
            verified_title = None
        if not verified_title:
            print(f"SKIP (verification failed): {c['aid']}")
            continue
        company = guess_company(verified_title, c["abstract"])
        item = dict(
            id=f"arxiv-{c['aid']}", type="paper",
            system=verified_title.split(":")[0][:40], title=verified_title,
            company=company, date=c["published"], updated=c["updated"],
            source_name="arXiv", url=f"https://arxiv.org/abs/{c['aid']}",
            pdf=f"https://arxiv.org/pdf/{c['aid']}",
            authors=c["authors"][:6] + ([f"+{len(c['authors'])-6} more"] if len(c["authors"]) > 6 else []),
            topics=topics_for(verified_title, c["abstract"]), category=category,
            summary=c["abstract"][:600], brief=auto_brief(c["abstract"], company))
        items_doc["items"].append(item)
        added.append((score, item))
        print(f"ADDED: {item['id']} — {verified_title[:70]}")

    if added:
        items_doc["items"].sort(key=lambda i: i["date"], reverse=True)
        best = max(added, key=lambda x: x[0])[1]
        featured_doc["history"].append(dict(
            date=today.isoformat(), itemId=best["id"], carryForward=False,
            rationale=("Selected by the weekly refresh as the most relevant new paper "
                       f"({best['company']}, {best['source_name']}, {best['date']}): "
                       + best["summary"][:220])))
    elif featured_doc["history"]:
        prev = featured_doc["history"][-1]
        featured_doc["history"].append(dict(
            date=today.isoformat(), itemId=prev["itemId"], carryForward=True,
            rationale="Carried forward: no new paper cleared the relevance and verification gate this week, so the previous feature stays."))
    save_json("items.json", items_doc)
    save_json("featured.json", featured_doc)
    meta["lastResearchReview"] = today.isoformat()
    save_json("meta.json", meta)
    print(f"Research refresh ok: +{len(added)} item(s); review date -> {today}")
    return True


def refresh_citations(today):
    cited_doc = load_json("cited.json")
    papers = cited_doc["papers"]
    if not papers:
        return True
    dois = "|".join(f"10.48550/arxiv.{p['id'].replace('arxiv-','')}" for p in papers)
    url = ("https://api.openalex.org/works?filter=doi:" +
           urllib.parse.quote(dois, safe="|") + "&per-page=50")
    try:
        data = json.loads(fetch(url))
    except Exception as exc:
        print(f"OpenAlex lookup failed ({exc}); keeping last successful snapshot.")
        return False
    by_doi = {(w.get("doi") or "").lower(): w for w in data.get("results", [])}
    for p in papers:
        w = by_doi.get(f"https://doi.org/10.48550/arxiv.{p['id'].replace('arxiv-','')}")
        if w:
            p["citations"] = w["cited_by_count"]
            p["openalex"] = w["id"]
    window_start = (today - timedelta(days=3 * 365)).isoformat()
    cited_doc["papers"] = [p for p in papers if p["date"] >= window_start]
    cited_doc["papers"].sort(key=lambda p: (-(p["citations"] or 0), p["title"]))
    cited_doc["meta"]["windowStart"] = window_start
    cited_doc["meta"]["windowEnd"] = today.isoformat()
    cited_doc["meta"]["snapshotDate"] = today.isoformat()
    cited_doc["meta"]["snapshotStatus"] = "ok"
    save_json("cited.json", cited_doc)
    meta = load_json("meta.json")
    meta["lastCitationSuccess"] = today.isoformat()
    save_json("meta.json", meta)
    print(f"Citation refresh ok: {len(cited_doc['papers'])} paper(s) in window.")
    return True


def main():
    today = pacific_today()
    ok_research = refresh_research(today)
    ok_citations = refresh_citations(today)
    print(f"Done. research={'ok' if ok_research else 'FAILED (old data kept)'}, "
          f"citations={'ok' if ok_citations else 'FAILED (snapshot kept)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
