# DFIS data update schedule

This policy uses API-Football as the initial live-data provider, while keeping the
scheduler provider-independent. The provider key is supplied only through a backend
environment variable; it must never be committed or exposed to the frontend.

## Calendar and pre-match data

- The fixture calendar rolls forward using the application's local timezone.
- Refresh the schedule four times per local day: 00:00, 06:00, 12:00, and 18:00.
- Refresh injury information once per fixture in the 24 hours before kickoff.
- Refresh lineups once per fixture when the kickoff is within 75 minutes.
- Persist successful-refresh markers so restarts do not repeat completed jobs.

## Live matches

- Poll the provider's batched live-fixtures endpoint every 15 minutes during normal
  match time.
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
outbound provider request, reserve capacity for lineup/injury and live-match work,
record failures, and stop non-critical refreshes before the daily cap is reached.
The scheduler must prioritize in this order when the budget is constrained:

1. Active live fixtures, especially minute 75 onward.
2. Confirmed lineup refreshes close to kickoff.
3. One-time pre-match injury refreshes.
4. Four daily fixture-calendar refreshes.
5. Optional statistics backfills and retries.

If many matches overlap, the global live-fixtures request should batch them. Fixture-
specific endpoints (lineups, injuries, detailed statistics) still consume separate
requests and may need prioritization. The requested one-minute final-phase cadence is
therefore best-effort under the 100/day cap until real competition volume and API
response coverage have been measured.

## Bayesian model boundaries

- Pre-match evidence updates the pre-match forecast and is timestamped.
- Live scores/events update a separate live forecast; they never overwrite the
  archived pre-match probabilities.
- A major event is applied once to the live state, using event deduplication.
- Completed matches update long-term model parameters once, after final status is
  confirmed. Polling the same final score must not train the model repeatedly.

## Implementation status

The cadence and pure scheduling rules are implemented and unit-testable. A persistent
request ledger, provider adapter, event store, and background worker are still required
before this policy can run automatically against the API.
