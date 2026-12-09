# DFIS news and historical intelligence

Every scheduled data cycle should check more than scores. It should also discover new
football intelligence from official club channels and reputable media, including
press conferences, official injury statements, player interviews, match reports and
relevant announcements.

## Refresh policy

- Scan news on the same six-hour cadence as the fixture calendar (four times per day).
- Give additional priority to press-conference and team-news discovery in the 48 hours
  before each kickoff.
- Reconcile historical results incrementally when new matches finish, and run a daily
  consistency check for corrections or missing records. Do not download the entire
  historical archive on every update.
- Store source URL, publisher, publication time, retrieval time, category, linked team
  and fixture IDs, evidence status, extracted claims, and a content fingerprint.
- Deduplicate by stable source/content identity. Updates to an existing article should
  be recorded as revisions rather than silently overwriting the earlier evidence.

## Evidence quality and Bayesian use

- Official club statements and official press-conference transcripts are highest-trust
  evidence for team news.
- Reputable media reports may be retained with publisher and attribution.
- Unverified social posts, rumors and unsupported AI-generated summaries must not
  directly alter model probabilities.
- AI may classify, summarize, link entities and extract claims, but must preserve the
  original source and quote/claim provenance. It must not invent facts or treat a
  generated summary as an independent source.
- Only new, pre-kickoff, match-relevant evidence can trigger a pre-match recalculation.
- A single fact reported by multiple outlets must be clustered as one underlying event,
  not counted as independent Bayesian evidence several times.
- Post-kickoff news must never rewrite the archived pre-match forecast.

## Source separation

Structured match facts (fixtures, scores, lineups, events and statistics) come from
football data providers. News and press-conference material require a separate
publisher/official-source ingestion layer; API-Football's 100-request daily allowance
must not be assumed to include unlimited news search or press-conference transcripts.

## Implementation status

This commit adds refresh policies and tests only. News-provider connectors, article
fetching, source verification, entity linking, persistence, and AI extraction are not
yet implemented. Those require choosing accessible official feeds and reputable
publishers, with source-specific terms and rate limits respected.
