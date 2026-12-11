# DFIS data update schedule

ESPN is the authoritative fixture list. API-Football may only enrich those same
fixtures after strict competition, home/away team, and kickoff matching. API-Football
does not create canonical fixtures. Its key is supplied only through a backend
environment variable and must never reach the frontend.

## Coordinated six-hour refresh batch

At 00:00, 06:00, 12:00 and 18:00 in the configured local timezone, run one coordinated
refresh cycle. Do not scatter these routine categories into independent jobs:

1. Refresh the rolling fixture calendar.
2. Incrementally reconcile newly completed historical matches and run consistency checks.
3. Scan football news and official club announcements.
4. Prioritize press conferences and team news relevant to upcoming fixtures.
5. Refresh injury information for fixtures whose one-time pre-match check is due.

The orchestration cycle should collect work first, deduplicate it, then dispatch it under
one shared provider/source budget. "One batch" means one coordinated update cycle; it
does not imply every provider endpoint can return every data type in a single HTTP call.
History is incremental, not a full archive download every six hours. News facts are
deduplicated across publishers and retain source provenance.

## Lineup release batch

- Assume lineups are generally available around 60 minutes before kickoff.
- At kickoff minus 50 minutes, collect all fixtures due for lineup refresh into one
  coordinated lineup batch.
- Fetch all eligible fixtures in that cycle and persist each fixture's completion
  marker only after a successful response.
- Do not repeatedly poll lineups for the same fixture after success.
- The provider may require a separate fixture-specific request for each match; the
  scheduler must reserve quota for the whole batch and prioritize fixtures consistently.
- If a lineup is not yet published at the batch time, record that state and use a
  deliberate retry policy rather than silently marking a successful lineup fetch.

Injury information remains a one-time check within 24 hours before kickoff and is
included in the next coordinated six-hour refresh cycle when due. A later implementation
may add a narrow just-before-kickoff retry only for a provider response that explicitly
says the data is not yet available.

## Live matches

- Poll the batched live-fixtures endpoint every 15 minutes during normal match time.
- From elapsed minute 75 onward, poll every minute.
- Consume score and event information from the same live-fixtures response where the
  provider supplies it. Do not issue one extra API request for every goal or card.
- Detect major events (goals, own goals, penalties, red cards) and deduplicate them
  using a stable fixture/event fingerprint. Each event may trigger one live-model
  recalculation, not repeated recalculations on every poll.
- A provider poll observes an event; it cannot guarantee instantaneous event delivery.

## Request-budget rules

The free-plan target is 100 requests per provider day, with the provider's separate
per-minute limit also enforced. This is a hard global budget shared by all competitions
and fixtures, not 100 requests per match. Batch live fixtures and cache unchanged data.

A persistent request ledger is required before production scheduling: count each
outbound provider request, reserve capacity for lineup batches and live-match work,
record failures, and stop non-critical refreshes before the daily cap is reached.
The scheduler must prioritize:

1. Active live fixtures, especially minute 75 onward.
2. The kickoff-minus-50-minute lineup batch.
3. Due one-time pre-match injury updates.
4. The coordinated six-hour refresh batch.
5. Optional statistics backfills and retries.

If many matches overlap, the global live-fixtures request should batch them. Fixture-
specific lineup/injury/statistics endpoints still consume separate requests. The requested
one-minute final-phase cadence is best-effort under the 100/day cap until actual
competition volume and API coverage are measured.

## Bayesian model boundaries

- Pre-match evidence updates the pre-match forecast and is timestamped.
- Live scores/events update a separate live forecast; they never overwrite archived
  pre-match probabilities.
- A major event is applied once to the live state, using event deduplication.
- Completed matches update long-term model parameters once, after final status is
  confirmed. Polling the same final score must not train the model repeatedly.

## Current collection jobs

- `python -m app.jobs.sync_fixtures schedule` refreshes ESPN's rolling calendar and, when
  enabled, checks a bounded number of completed matches for ESPN data gaps before asking
  API-Football for only missing xG or player ratings. It also runs the historical backfill
  below in the same scheduled batch.
- `python -m app.jobs.sync_fixtures live` refreshes ESPN's live scoreboard during the
  configured kickoff window.
- `python -m app.jobs.collect_match_history` can run by itself for a manual backfill; the
  daily schedule command already invokes it. It backfills ESPN scoreboards month-by-month
  from `DFIS_HISTORY_START_DATE` (default `2023-07-01`) and collects up to 40 completed
  match summaries per run. Its database cursor resumes from the next month, and per-match
  completion markers prevent re-collecting finished work.

Every collected completed match writes two `dfis_team_match_facts` rows, one per team,
with goals for/against, ESPN attack and defense statistics, xG/xGA where available, and
field-level provenance. Player statistics remain in `dfis_match_enrichments`. API-Football
xG fills only empty xG fields. Both datasets are backend-only and form the historical
training base for future Bayesian updates. Apply migrations `0006_match_enrichments.sql`
and `0008_incremental_team_learning.sql` before running the schedule job. The schedule
job bootstraps compact averages from valid finished facts during migration, then
applies a bounded online update to both teams after each finished match. A match is
applied once; incomplete or score-inconsistent facts are quarantined. Per-team means,
versions and receipts remain after raw facts are later archived.

ESPN's scoreboard and summary endpoints are undocumented and can change. API-Football
coverage and field availability vary by competition, season, match, and subscription;
missing values remain null/absent instead of being converted to zero.

The live polling cadence is best-effort. It is not a one-minute event guarantee, and
provider quota, service availability, or delayed source updates can delay displayed
scores. News, lineups, injury refreshes, historical model training and prediction
snapshot generation still require separate ingestion/model jobs.
