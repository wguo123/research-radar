# Research Radar

A static site tracking LLMs and generative methods in ads targeting, retrieval,
and ranking, plus adjacent search and organic recommendation work. Every item is
a verified public primary source: arXiv records are title-checked against the
arXiv API, industry reports link to the publisher's own engineering blog.

## Layout

- `index.html` — the whole site (no app server; serve the folder over HTTP)
- `data/items.json` — feed / archive items with editorial briefs
- `data/cited.json` — Most-cited set with OpenAlex counts and window metadata
- `data/featured.json` — Featured-paper history (dated picks + rationales)
- `data/meta.json` — last successful research-review and citation dates
- `scripts/refresh.py` — weekly refresh (see below)
- `.github/workflows/weekly-refresh.yml` — Mondays 17:00 UTC + manual dispatch

## Publishing

Deploy the repository root as a static site (GitHub Pages: deploy from branch,
root folder). The audience is public by the owner's decision.

## Weekly refresh

`scripts/refresh.py` searches arXiv from the last successful review date (with a
one-week overlap), applies a strict relevance gate, re-verifies every candidate
by arXiv ID + title match, adds at most five items, rotates or carries forward
the Featured paper with a dated history entry, and refreshes OpenAlex citation
counts for the Most-cited window. Failed lookups keep the last good data;
research and citation success dates are tracked independently. Briefs written by
the automation are abstract-derived and labelled as such.

## Reading list

Saved items are stored in the browser's localStorage under
`research-radar-saved-v1`, keyed by stable item IDs.
