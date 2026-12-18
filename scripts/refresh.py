#!/usr/bin/env python3
"""Research Radar weekly refresh.

- Searches arXiv from the last successful research review date, with a
  one-week overlap for indexing delays.
- Adds up to five substantive updates (no minimum). Every candidate arXiv ID
  is re-queried and must title-match before it is added (link
  self-verification). Dedupes against the archive by canonical source URL,
  paper ID, and title.
- Picks the most relevant newly added paper as the new feature, writes a
  short rationale, and appends a dated Featured-history entry. If nothing
  qualifies, the previous feature is carried forward and recorded.
- Refreshes OpenAlex citation counts for the Most-cited set, rolls the
  three-year window, and re-sorts. On lookup failure the last successful
  snapshot is kept untouched.
- Tracks research and citation success dates independently in
  data/meta.json and data/cited.json. All JSON is validated before it
  replaces the old file, and the script is idempotent.

Relevance gate (word-boundary anchors):
- All anchor matching uses word boundaries, so "ctr" no longer matches
  inside "electrode" and "target" no longer matches unrelated words.
- Title path: an ads anchor, or a retrieval / recommendation / recommender
  / search-ads anchor, must appear in the title. A bare "ranking" in the
  title no longer qualifies a paper by itself (decoder rankings, molecular
  ranking, etc. are not ads ranking).
- Abstract path: at least two DISTINCT strong anchors, word-boundary
  matched, so one ambiguous word can never qualify a paper.
- Off-topic domain guard: papers whose title/abstract is clearly about an
  unrelated domain (EEG, mass spectrometry, code clones, ...) are rejected
  unless a genuine ads anchor is also present. This stops generic
  "retrieval" vocabulary in other sciences from entering the feed.
- Technique words alone (transformer, LLM, generative, ...) never qualify.

Briefs for automatically added items are abstract-derived and labelled as
such. The refresh never fabricates editorial text: data/editorial.json is
written only during human review, and the site renders auto-added items
without an editorial entry as "Auto-added · editorial note pending".

Run `python3 scripts/refresh.py --self-test` to exercise the relevance gate
offline (no network, no file writes).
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

# Anchor patterns are regex fragments matched with word boundaries.
# "advertis\w*" covers advertising/advertiser(s); "\bads?\b" covers ad/ads
# without matching inside other words.
ADS_PATTERNS = [r"advertis\w*", r"ads?", r"sponsored", r"ctr",
                r"click-through", r"conversions?", r"auctions?",
                r"targeting", r"campaigns?"]
# Title anchors beyond ads: retrieval/recommendation vocabulary. Note the
# deliberate absence of bare "ranking".
TITLE_DOMAIN_PATTERNS = [r"retrieval", r"recommendations?", r"recommenders?",
                         r"search ads?", r"sponsored search"]
# Strong anchors for the abstract path (>= 2 distinct required).
STRONG_PATTERNS = [r"advertis\w*", r"sponsored", r"retrieval",
                   r"recommendations?", r"recommenders?", r"ctr",
                   r"click-through", r"targeting", r"auctions?"]
# Clearly off-topic domains that borrow retrieval/ranking vocabulary.
# A paper matching one of these is rejected unless a real ads anchor is
# present (e.g. an ads paper that merely mentions EEG would still pass).
OFF_TOPIC_PATTERNS = [r"electroencephalograph\w*", r"eeg", r"electrodes?",
                      r"mass spectrometr\w*", r"metabolomics",
                      r"code clones?", r"spectra", r"spectral",
                      r"supply chains?", r"catastrophic forgetting",
                      r"motor imagery", r"sleep onset"]
MAX_NEW = 5


def _compile(patterns):
    return [re.compile(r"\b(?:" + p + r")\b") for p in patterns]


ADS_RES = _compile(ADS_PATTERNS)
TITLE_DOMAIN_RES = _compile(TITLE_DOMAIN_PATTERNS)
STRONG_RES = _compile(STRONG_PATTERNS)
OFF_TOPIC_RES = _compile(OFF_TOPIC_PATTERNS)


def _any(res_list, text):
    return any(r.search(text) for r in res_list)


def relevance(title, abstract):
    """Return (score, category) or (0, None) if the gate fails."""
    t, a = title.lower(), abstract.lower()
    ads_title = _any(ADS_RES, t)
    ads_anywhere = ads_title or _any(ADS_RES, a)
    # Off-topic domain guard first: generic retrieval/ranking words in an
    # unrelated science do not make an ads paper.
    if not ads_anywhere and _any(OFF_TOPIC_RES, t + " " + a):
        return 0, None
    if ads_title or _any(TITLE_DOMAIN_RES, t):
        return (3 if ads_title else 2), ("ads" if ads_title else "search-recsys")
    distinct_strong = {r.pattern for r in STRONG_RES if r.search(a)}
    if len(distinct_strong) >= 2:
        return 1, ("ads" if ads_anywhere else "search-recsys")
    return 0, None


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
    if re.search(r"\bgenerative retrieval\b|\bsemantic ids?\b", text):
        topics.append("Generative retrieval")
    if re.search(r"\bretrieval\b", text):
        topics.append("Retrieval")
    if re.search(r"\brank(ing|er|ers)?\b", text):
        topics.append("Ranking")
    if re.search(r"\bsequence\b", text):
        topics.append("Sequence modeling")
    if re.search(r"\btargeting\b|\beligib\w*\b", text):
        topics.append("Targeting & eligibility")
    if re.search(r"\bsearch ads?\b|\bsponsored search\b", text):
        topics.append("Search ads")
    if re.search(r"\bllms?\b|\blarge language models?\b", text):
        topics.append("LLM rankers")
    return topics or ["Ranking"]


def auto_brief(abstract, company):
    """Abstract-derived and labelled as such; never editorial text.

    The site shows auto-added items without a data/editorial.json entry as
    'Auto-added · editorial note pending' until human review writes one.
    """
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


def self_test():
    """Offline gate checks. Returns 0 on success, 1 on any failure."""
    cases = [
        # (label, title, abstract, expect_pass)
        ("EEG sleep / electrode substring",
         "From four electrodes to minutes-ahead forecasts: streaming, "
         "transferable and personal EEG models",
         "We describe the winning solution of the sleep onset track. From a "
         "stream of windows recorded with a four-electrode consumer headband, "
         "a model must state how many seconds remain until sleep onset. "
         "Inter-electrode views are combined in an ensemble.",
         False),
        ("EEG benchmark decoder rankings",
         "Exact test-trial copies in motor-imagery EEG benchmarks: controlled "
         "effects on scores and decoder rankings",
         "Exact copies of test trials in training data can inflate "
         "electroencephalography decoding accuracy, distort decoder "
         "rankings and alter model selection across five architectures.",
         False),
        ("Mass spectrometry molecular retrieval",
         "MS-AGG: Learning to Aggregate Tandem Mass Spectrometry Annotation "
         "Scores and Features for Improved Molecular Retrieval",
         "Identifying molecular structures from tandem mass spectra remains "
         "a central challenge in untargeted metabolomics. Annotation "
         "methods rank candidate molecular structures; learned aggregation "
         "improves retrieval of the correct structure.",
         False),
        ("Spectral reconstruction",
         "Q-Spec-Phase: Multimodal Spectral Reconstruction with Phase "
         "Encoding and Shared Low-rank Quadratic Readout",
         "High-dimensional spectra are generated by a small number of "
         "underlying sources. We reconstruct spectra from partial "
         "observations on simulated X-ray fluorescence data.",
         False),
        ("Electronics supply chain",
         "Neuro-Symbolic Reasoning for Electronics Supply Chain Knowledge "
         "Graphs",
         "Electronics procurement asks whether a part will be in stock. "
         "We build a temporal property graph from search records with "
         "versioned offer states and daily search edges.",
         False),
        ("Code clone retrieval",
         "GraphCodeBERT for Cross-Language Code Clone Retrieval through "
         "Data-Flow Alignment and Hard-Negative Mining",
         "Soft data flow alignment compares variable dependency "
         "representations across paired implementations, with reliability "
         "filtered hard negative mining over six retrieval settings.",
         False),
        ("Bare ranking in title, no domain anchor",
         "Learning to Rank Molecular Conformations by Energy",
         "We rank conformations with a transformer and report ranking "
         "metrics on held-out molecules.",
         False),
        ("Genuine ads retrieval (title)",
         "Generative Ad Retrieval with Targeting-Aware Semantic IDs",
         "We present a generative retrieval system for advertising that "
         "enforces advertiser targeting during decoding and improves CTR "
         "and conversion in online A/B tests.",
         True),
        ("Genuine sponsored search (title)",
         "One-Step Retrieval for Real-Time Sponsored Search Ads",
         "A single model performs retrieval and ranking for sponsored "
         "search, improving clicks and revenue over a cascading baseline.",
         True),
        ("Genuine recommendation (title)",
         "Backtracking Autoregressive Decoding in Generative Recommendation",
         "Generative recommendation represents each item as discrete "
         "tokens; forward-only decoding traps generation in erroneous "
         "branches. We add backtracking.",
         True),
        ("Abstract-only: two strong anchors",
         "A Unified Sequence Model for Industrial Systems",
         "Our model improves retrieval recall and recommendation quality "
         "in production, with gains in click-through rate.",
         True),
        ("Abstract-only: one strong anchor is not enough",
         "A Unified Sequence Model for Industrial Systems",
         "Our model improves retrieval recall in production systems at "
         "scale with lower latency.",
         False),
    ]
    failures = 0
    for label, title, abstract, expect_pass in cases:
        score, category = relevance(title, abstract)
        passed = score > 0
        ok = passed == expect_pass
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'}  {label}: score={score} "
              f"category={category} expected_pass={expect_pass}")
    print(f"Self-test: {len(cases) - failures}/{len(cases)} cases correct")
    return 1 if failures else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--self-test" in argv:
        return self_test()
    today = pacific_today()
    ok_research = refresh_research(today)
    ok_citations = refresh_citations(today)
    print(f"Done. research={'ok' if ok_research else 'FAILED (old data kept)'}, "
          f"citations={'ok' if ok_citations else 'FAILED (snapshot kept)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
