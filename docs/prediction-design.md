# DFIS Prediction Design

## 1. Two independent probability tracks

### Model-only track (authoritative baseline)
Estimate team scoring rates and outcome probabilities from football evidence:
- Long-run attack and defence strength, with shrinkage and uncertainty.
- Home advantage and competition context.
- Recent form as a fast-moving component, separate from long-run strength.
- Lineups, injuries/suspensions when reliable, rest, travel, and schedule congestion.
- Match statistics and xG when available and quality-checked.

The model-only probability must be computed and persisted before any odds reference is applied.

### Market-reference track (secondary)
When odds are available:
- Convert decimal odds into raw implied probabilities.
- Remove bookmaker margin using a documented method.
- Preserve timestamp, bookmaker/source, market type, and source quality.
- Do not use future or post-kickoff odds in a pre-match prediction.

Odds are contextual evidence, not ground truth.

## 2. Bounded odds adjustment

Keep the odds-informed forecast separate from the model-only forecast.

A configurable blending approach may be evaluated:

P_final = (1 - w) * P_model + w * P_market

Constraints:
- w is configurable and has a conservative hard maximum.
- Missing, stale, incomplete, or low-quality odds imply w = 0.
- The first production baseline should use w = 0 until walk-forward tests establish that odds add value.
- Any later weight must be learned or selected only on past training/validation windows, never on the final test period.
- The system must log P_model, P_market, w, P_final, and the reason for the selected weight.
- The market reference can never replace or mutate P_model.

The blend is a candidate design, not an assumption that market odds improve accuracy.

## 3. Evaluation and governance

Evaluate model-only and odds-informed forecasts side by side using chronological walk-forward testing:
- Log loss
- Brier score
- Accuracy
- Calibration by probability bucket
- Performance by competition and forecast horizon

Only retain an odds adjustment if it improves out-of-sample probability quality consistently and does not create material calibration regressions in important segments.

## 4. Live predictions

For in-play forecasts, live match evidence (score, minute, red cards, substitutions, shots, xG, and match tempo) drives the update. Pre-match odds may be retained as historical context but must not dominate the live state.

## 5. Non-goals

- Do not optimize for betting profit or select bets.
- Do not treat bookmaker odds as labels or as the source of truth.
- Do not conceal how much the market reference changed the forecast.
