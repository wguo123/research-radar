#!/usr/bin/env python3
"""Research Radar weekly refresh.

Retrieval is deliberately narrow and scored, because the reader cares about
ads ranking, ads retrieval, targeting, E2E system optimization, and general
recommendation techniques — in that order — and a week that adds one or two
strong papers beats a week that adds five marginal ones.

Pipeline:
- Runs several targeted arXiv queries (advertising ranking, ad retrieval,
  sponsored search, CTR/CVR prediction, conversion modeling, ad targeting,
  generative recommendation, recommender-system ranking, semantic-ID
  retrieval, two-tower retrieval, ranking-model serving) instead of one
  broad query, merges and dedupes by arXiv ID, and sleeps ~3s between
  arXiv API calls to respect arXiv's rate guidance.
- Scores every candidate with score_candidate(): word-boundary anchor
  matching throughout, an off-topic domain guard, and weighted signals for
  ads context, stage vocabulary (retrieval / ranking / targeting / auction /
  serving), technique vocabulary, known industry company, production
  evidence, and scale — minus penalties for off-topic domains,
  benchmark/dataset-only framing, and purely theoretical framing.
- Gate: (ads context) OR (recsys context AND a stage or technique signal),
  AND total score >= SCORE_THRESHOLD. At most MAX_NEW papers are added;
  there is no minimum.
- Every added arXiv ID is re-queried and must title-match before it is
  added (link self-verification). Dedupes against the archive by canonical
  source URL, paper ID, and title.
- The featured pick is the highest-scoring added paper; its rationale
  states the relevance score and the top signals. If nothing qualifies,
  the previous feature is carried forward and recorded.
- Refreshes OpenAlex citation counts for the Most-cited set, rolls the
  three-year window, and re-sorts. On lookup failure the last successful
  snapshot is kept untouched.
- Tracks research and citation success dates independently in
  data/meta.json and data/cited.json. All JSON is validated before it
  replaces the old file, and the script is idempotent.

Briefs for automatically added items are abstract-derived and labelled as
such. The refresh never fabricates editorial text: data/editorial.json is
written only during human review, and the site renders auto-added items
without an editorial entry as "Auto-added · editorial note pending".

Run `python3 scripts/refresh.py --self-test` to exercise the scoring rubric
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

MAX_NEW = 5
SCORE_THRESHOLD = 6.0
ARXIV_SLEEP_S = 3.0
RESULTS_PER_QUERY = 50

# Targeted queries, one per interest area. Phrase search keeps each result
# set on-domain; the rubric then decides what actually enters the feed.
_CATS = "(cat:cs.IR OR cat:cs.LG OR cat:cs.AI)"
ARXIV_QUERIES = [
    ("advertising ranking",
     f'{_CATS} AND (all:"advertising ranking" OR all:"ad ranking" '
     f'OR all:"ads ranking")'),
    ("ad retrieval",
     f'{_CATS} AND (all:"ad retrieval" OR all:"ads retrieval" '
     f'OR all:"advertising retrieval")'),
    ("sponsored search",
     f'{_CATS} AND (all:"sponsored search" OR all:"search advertising")'),
    ("CTR/CVR prediction",
     f'{_CATS} AND (all:"click-through rate prediction" '
     f'OR all:"CTR prediction" OR all:"CVR prediction" '
     f'OR all:"conversion rate prediction")'),
    ("conversion modeling",
     f'{_CATS} AND (all:"conversion modeling" OR all:"conversion modelling") '
     f'AND (all:"advertising" OR all:"ads")'),
    ("ad targeting",
     f'{_CATS} AND (all:"ad targeting" OR all:"advertising targeting" '
     f'OR all:"audience targeting")'),
    ("generative recommendation",
     f'{_CATS} AND (all:"generative recommendation" '
     f'OR all:"generative recommender")'),
    ("recommender system ranking",
     f'{_CATS} AND (all:"recommender system ranking" '
     f'OR all:"recommendation ranking")'),
    ("semantic ID retrieval",
     f'{_CATS} AND (all:"semantic ID" OR all:"semantic IDs") '
     f'AND (all:"retrieval" OR all:"recommendation")'),
    ("two-tower retrieval",
     f'{_CATS} AND (all:"two-tower" OR all:"dual encoder") '
     f'AND (all:"retrieval" OR all:"recommendation" OR all:"advertising")'),
    ("ranking model serving",
     f'{_CATS} AND (all:"ranking model serving" OR all:"model serving") '
     f'AND (all:"advertising" OR all:"recommendation" OR all:"ranking")'),
]

# Anchor patterns are regex fragments matched with word boundaries, so "ctr"
# never matches inside "electrode" and "ad" never matches inside other words.
# Each entry is (label, pattern); labels appear in the scoring reasons.
ADS_ANCHORS = [
    ("advertising", r"advertis\w*"),
    ("ad/ads", r"ads?"),
    ("sponsored", r"sponsored"),
    ("ctr", r"ctr"),
    ("click-through", r"click-through"),
    ("cvr", r"cvr"),
    ("conversion", r"conversions?"),
    ("auction", r"auctions?"),
    ("campaign", r"campaigns?"),
]
RECSYS_ANCHORS = [
    ("recommendation", r"recommendations?"),
    ("recommender", r"recommenders?"),
    ("recsys", r"recsys"),
    ("collaborative filtering", r"collaborative filtering"),
]
# Stage vocabulary: the parts of the ads stack the reader works on.
STAGE_ANCHORS = {
    "retrieval": [r"retrieval", r"candidate generation",
                  r"nearest neighbou?r search", r"approximate nearest"],
    "ranking": [r"ranking", r"rankers?", r"re-?ranking",
                r"learning to rank", r"listwise", r"pointwise"],
    "targeting": [r"targeting", r"eligib\w*", r"audience"],
    "auction/bidding": [r"auctions?", r"bidding", r"bids?",
                        r"pacing", r"budget allocation"],
    "serving/e2e": [r"serving", r"latency", r"end-to-end", r"e2e",
                    r"inference cost", r"qps", r"throughput"],
}
TECHNIQUE_ANCHORS = [
    ("generative retrieval", r"generative retrieval"),
    ("generative recommendation", r"generative recommendations?"),
    ("semantic id", r"semantic ids?"),
    ("two-tower", r"two-tower"),
    ("dual encoder", r"dual encoders?"),
    ("sequence modeling", r"sequence model\w*"),
    ("llm ranker", r"llm rankers?|llm-based ranking|llm ranking"),
    ("foundation model", r"foundation models?"),
    ("embeddings", r"embeddings?"),
    ("multi-task", r"multi-task|multitask"),
    ("feature interaction", r"feature (?:cross\w*|interactions?|engineering)"),
    ("calibration", r"calibration"),
    ("tokenization", r"tokeni[sz]ation|discrete tokens?"),
    ("reinforcement learning", r"reinforcement learning"),
    ("user modeling", r"user model\w*"),
]
PRODUCTION_PATTERNS = [r"deployed", r"deployment", r"production",
                       r"online a/b", r"a/b tests?", r"live traffic",
                       r"real-world", r"industrial"]
SCALE_PATTERNS = [r"(?:million|billion)s? (?:of )?(?:users|queries|requests|ads|items|impressions)",
                  r"hundreds of millions", r"daily active", r"qps"]
# Clearly off-topic domains that borrow retrieval/ranking vocabulary.
OFF_TOPIC_PATTERNS = [r"electroencephalograph\w*", r"eeg", r"electrodes?",
                      r"mass spectrometr\w*", r"metabolomics",
                      r"code clones?", r"spectra", r"spectral",
                      r"supply chains?", r"catastrophic forgetting",
                      r"motor imagery", r"sleep onset"]
BENCHMARK_PATTERNS = [r"benchmarks?", r"datasets?"]
THEORY_PATTERNS = [r"theorems?", r"proofs?", r"theoretical",
                   r"convergence guarantee"]


def _compile_labeled(anchors):
    return [(label, re.compile(r"\b(?:" + p + r")\b")) for label, p in anchors]


def _compile(patterns):
    return [re.compile(r"\b(?:" + p + r")\b") for p in patterns]


ADS_RES = _compile_labeled(ADS_ANCHORS)
RECSYS_RES = _compile_labeled(RECSYS_ANCHORS)
STAGE_RES = {stage: _compile(pats) for stage, pats in STAGE_ANCHORS.items()}
TECHNIQUE_RES = _compile_labeled(TECHNIQUE_ANCHORS)
PRODUCTION_RES = _compile(PRODUCTION_PATTERNS)
SCALE_RES = _compile(SCALE_PATTERNS)
OFF_TOPIC_RES = _compile(OFF_TOPIC_PATTERNS)
BENCHMARK_RES = _compile(BENCHMARK_PATTERNS)
THEORY_RES = _compile(THEORY_PATTERNS)


def _matched_labels(labeled_res, text):
    return [label for label, r in labeled_res if r.search(text)]


def _any(res_list, text):
    return any(r.search(text) for r in res_list)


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
                       ("Amazon", ["Amazon"]),
                       ("Microsoft", ["Microsoft", "LinkedIn"]),
                       ("Airbnb", ["Airbnb"]),
                       ("Spotify", ["Spotify"]),
                       ("Uber", ["Uber"]),
                       ("eBay", ["eBay"])]:
        if any(p in text for p in pats):
            return name
    return "Academic / other"


def score_candidate(title, abstract, company=None):
    """Score one candidate paper.

    Returns (score, category, reasons). Category is "ads" when genuine ads
    anchors are present, else "search-recsys"; it is None when the context
    gate fails (no ads context, and no recsys context with a stage or
    technique signal). A paper is accepted iff category is not None and
    score >= SCORE_THRESHOLD. Reasons are short human-readable signal
    strings, strongest first, used in logs and the featured rationale.
    """
    t, a = title.lower(), abstract.lower()
    if company is None:
        company = guess_company(title, abstract)
    reasons = []  # (points, text)
    score = 0.0

    def add(points, text):
        nonlocal score
        if points:
            score += points
            reasons.append((points, text))

    ads_title = _matched_labels(ADS_RES, t)
    ads_abstract = _matched_labels(ADS_RES, a)
    recsys_title = _matched_labels(RECSYS_RES, t)
    recsys_abstract = _matched_labels(RECSYS_RES, a)
    stages_title = [s for s, res in STAGE_RES.items() if _any(res, t)]
    stages_abstract = [s for s, res in STAGE_RES.items() if _any(res, a)]
    techniques = _matched_labels(TECHNIQUE_RES, t + " " + a)
    production = _any(PRODUCTION_RES, t + " " + a)
    scale = _any(SCALE_RES, t + " " + a)
    known_company = company != "Academic / other"

    # --- Positive signals -------------------------------------------------
    if ads_title:
        add(min(4.0 * len(ads_title), 8.0),
            f"ads anchors in title ({', '.join(ads_title)})")
    if ads_abstract:
        add(min(1.5 * len(ads_abstract), 6.0),
            f"ads anchors in abstract ({', '.join(ads_abstract)})")
    if recsys_title:
        add(3.5, f"recsys context in title ({', '.join(recsys_title)})")
    elif recsys_abstract:
        add(min(1.0 * len(recsys_abstract), 2.0),
            f"recsys context in abstract ({', '.join(recsys_abstract)})")
    if stages_title:
        add(min(2.0 * len(stages_title), 6.0),
            f"stage in title ({', '.join(stages_title)})")
    extra_stages = [s for s in stages_abstract if s not in stages_title]
    if extra_stages:
        add(min(0.75 * len(extra_stages), 3.0),
            f"stage in abstract ({', '.join(extra_stages)})")
    if techniques:
        add(min(1.5 * len(techniques), 6.0),
            f"techniques ({', '.join(techniques)})")
    if known_company:
        add(3.0, f"industry company ({company})")
    if production:
        add(3.0, "production evidence")
    if scale:
        add(2.0, "scale signal")

    # --- Context gate ------------------------------------------------------
    ads_context = bool(
        ads_title
        or len(ads_abstract) >= 2
        or (ads_abstract and (stages_title or known_company or production)))
    recsys_context = bool(recsys_title or recsys_abstract)
    has_stage_or_technique = bool(stages_title or stages_abstract or techniques)

    # --- Penalties ---------------------------------------------------------
    off_topic = _any(OFF_TOPIC_RES, t + " " + a)
    if off_topic and not ads_context:
        add(-8.0, "off-topic domain guard")
    # Benchmark/dataset-ONLY framing: a recsys/ads paper that merely
    # evaluates on benchmarks is normal and not penalized; a paper whose
    # contribution is the benchmark/dataset itself, with no ads/recsys
    # system behind it, is.
    benchmark_framing = _any(BENCHMARK_RES, t) or (
        _any(BENCHMARK_RES, a) and not ads_context and not recsys_context)
    if benchmark_framing and not production and not known_company:
        add(-3.0, "benchmark/dataset framing, no production system")
    if _any(THEORY_RES, t + " " + a) and not production:
        add(-2.0, "theoretical framing, no production evidence")

    score = round(score, 2)
    if ads_context:
        category = "ads"
    elif recsys_context and has_stage_or_technique:
        category = "search-recsys"
    else:
        category = None
    reasons.sort(key=lambda x: -abs(x[0]))
    return score, category, [text for _, text in reasons]


def is_accepted(score, category):
    return category is not None and score >= SCORE_THRESHOLD


def relevance(title, abstract):
    """Back-compatible wrapper: (score, category) or (0, None) if rejected."""
    score, category, _ = score_candidate(title, abstract)
    return (score, category) if is_accepted(score, category) else (0, None)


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


def _parse_arxiv_entries(xml_bytes, since):
    root = ET.fromstring(xml_bytes)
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


def arxiv_search(since):
    """Run the targeted queries, merge, and dedupe by arXiv ID.

    A single query failing does not sink the run; only if every query fails
    does this raise, so the caller keeps the old data and review date.
    """
    merged = {}
    failures = 0
    for i, (label, q) in enumerate(ARXIV_QUERIES):
        if i:
            time.sleep(ARXIV_SLEEP_S)
        url = ("https://export.arxiv.org/api/query?search_query=" +
               urllib.parse.quote(q) +
               f"&start=0&max_results={RESULTS_PER_QUERY}"
               "&sortBy=submittedDate&sortOrder=descending")
        try:
            entries = _parse_arxiv_entries(fetch(url), since)
        except Exception as exc:
            failures += 1
            print(f"arXiv query '{label}' failed: {exc}")
            continue
        new = sum(1 for e in entries if e["aid"] not in merged)
        for e in entries:
            merged.setdefault(e["aid"], e)
        print(f"Query '{label}': {len(entries)} in window, {new} new")
    if failures == len(ARXIV_QUERIES):
        raise RuntimeError("all arXiv queries failed")
    return list(merged.values())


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
        company = guess_company(c["title"], c["abstract"])
        score, category, reasons = score_candidate(
            c["title"], c["abstract"], company)
        if is_accepted(score, category):
            scored.append((score, c, category, company, reasons))
    # Highest relevance first; newest first within the same score.
    scored.sort(key=lambda x: (x[0], x[1]["published"]), reverse=True)
    print(f"Candidates in window: {len(candidates)}; "
          f"passed relevance gate (score >= {SCORE_THRESHOLD}): {len(scored)}")
    added = []
    for score, c, category, company, reasons in scored:
        if len(added) >= MAX_NEW:
            break
        time.sleep(ARXIV_SLEEP_S)
        try:
            verified_title = arxiv_verify(c["aid"], c["title"])
        except Exception:
            verified_title = None
        if not verified_title:
            print(f"SKIP (verification failed): {c['aid']}")
            continue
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
        added.append((score, item, reasons))
        print(f"ADDED: {item['id']} score={score} category={category} — "
              f"{verified_title[:70]}")

    if added:
        items_doc["items"].sort(key=lambda i: i["date"], reverse=True)
        best_score, best, best_reasons = max(added, key=lambda x: x[0])
        featured_doc["history"].append(dict(
            date=today.isoformat(), itemId=best["id"], carryForward=False,
            rationale=(
                f"Selected by the weekly refresh as the highest-relevance new "
                f"paper (relevance score {best_score:g}, {best['company']}, "
                f"{best['source_name']}, {best['date']}). Top signals: "
                + "; ".join(best_reasons[:4]) + ".")))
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
    """Offline rubric checks. Returns 0 on success, 1 on any failure.

    Each case: (label, title, abstract, expected_category_or_None).
    Expected None means the paper must be rejected (context gate failure or
    score below threshold). Scores are printed so calibration is visible.
    """
    cases = [
        ("Ads ranking, production (high score)",
         "Scaling Ads Ranking with Multi-Task Sequence Modeling at Meta",
         "We deploy a multi-task sequence modeling ranker for advertising "
         "at Meta, improving CTR and conversion prediction for hundreds "
         "of millions of users. Online A/B tests show revenue gains with "
         "lower serving latency in production.",
         "ads"),
        ("Sponsored-search retrieval",
         "One-Step Retrieval for Real-Time Sponsored Search Ads",
         "A single model performs retrieval and ranking for sponsored "
         "search advertising, improving clicks and conversion over a "
         "cascading baseline in production.",
         "ads"),
        ("Generative recommendation technique, no ads framing",
         "Backtracking Autoregressive Decoding in Generative Recommendation",
         "Generative recommendation represents each item as a sequence of "
         "discrete tokens and autoregressively generates the target item. "
         "Forward-only decoding traps generation in erroneous branches; "
         "we add a backtracking mechanism for semantic ID decoding and "
         "improve retrieval recall on recommendation benchmarks.",
         "search-recsys"),
        ("Generic LLM-ranking benchmark, no recsys/ads system",
         "RankBench: Benchmarking LLM Ranking of Documents",
         "We present a benchmark dataset for evaluating how large "
         "language models rank documents by relevance, with theoretical "
         "analysis of ranking consistency across prompts.",
         None),
        ("EEG sleep / electrode substring",
         "From four electrodes to minutes-ahead forecasts: streaming, "
         "transferable and personal EEG models",
         "We describe the winning solution of the sleep onset track. From a "
         "stream of windows recorded with a four-electrode consumer "
         "headband, a model must state how many seconds remain until "
         "sleep onset. Inter-electrode views are combined in an ensemble.",
         None),
        ("Mass spectrometry molecular retrieval",
         "MS-AGG: Learning to Aggregate Tandem Mass Spectrometry Annotation "
         "Scores and Features for Improved Molecular Retrieval",
         "Identifying molecular structures from tandem mass spectra "
         "remains a central challenge in untargeted metabolomics. "
         "Annotation methods rank candidate molecular structures; learned "
         "aggregation improves retrieval of the correct structure.",
         None),
        ("Code clone retrieval",
         "GraphCodeBERT for Cross-Language Code Clone Retrieval through "
         "Data-Flow Alignment and Hard-Negative Mining",
         "Soft data flow alignment compares variable dependency "
         "representations across paired implementations, with reliability "
         "filtered hard negative mining over six retrieval settings.",
         None),
        ("Bare ranking in title, no domain context",
         "Learning to Rank Molecular Conformations by Energy",
         "We rank conformations with a transformer and report ranking "
         "metrics on held-out molecules.",
         None),
        ("One-anchor abstract is not enough",
         "A Unified Sequence Model for Industrial Systems",
         "Our model improves retrieval recall in production systems at "
         "scale with lower latency.",
         None),
        ("Abstract-only ads context with production",
         "A Unified Sequence Model for Industrial Systems",
         "Our model improves retrieval recall and recommendation quality "
         "in production, with gains in click-through rate and conversion "
         "for advertising campaigns.",
         "ads"),
        ("MovieLens explainability (marginal recsys)",
         "Towards Explainability with a Multi-Branch Gated and "
         "Cross-Attention Hybrid Rating Predictor Recommender System",
         "We combine collaborative embeddings with side features for "
         "rating prediction on MovieLens 100K and 1M datasets, explaining "
         "how much each source contributes to a prediction.",
         None),
    ]
    failures = 0
    scores = {}
    for label, title, abstract, expected_category in cases:
        score, category, reasons = score_candidate(title, abstract)
        accepted = is_accepted(score, category)
        scores[label] = score
        if expected_category is None:
            ok = not accepted
        else:
            ok = accepted and category == expected_category
        failures += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'}  {label}: score={score:g} "
              f"category={category} accepted={accepted} "
              f"expected={expected_category or 'rejected'}")
        print(f"      signals: {'; '.join(reasons) if reasons else '(none)'}")
    # Ordering check: a production ads-ranking paper must outscore a
    # technique-only generative-recommendation paper.
    ads_score = scores["Ads ranking, production (high score)"]
    genrec_score = scores["Generative recommendation technique, no ads framing"]
    ordering_ok = ads_score > genrec_score
    failures += 0 if ordering_ok else 1
    print(f"{'PASS' if ordering_ok else 'FAIL'}  Ordering: ads ranking "
          f"({ads_score:g}) > generative recommendation ({genrec_score:g})")
    total = len(cases) + 1
    print(f"Self-test: {total - failures}/{total} cases correct "
          f"(threshold {SCORE_THRESHOLD:g})")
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
