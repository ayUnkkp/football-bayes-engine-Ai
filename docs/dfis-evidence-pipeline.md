# DFIS complete evidence pipeline

## Time boundaries

| Pipeline | Permitted evidence | Output |
|---|---|---|
| Pre-match lambda model | Team ratings and process profiles known before kickoff, recent form, opponent matchup, H2H, lineup/bench, rotation, fitness, schedule, attack style, injury availability, competition context | Home/away expected-goal rates |
| Pre-match 1X2 calibration | Archived pre-match 1X2 probabilities from the raw v3 distribution plus the eventual result as a supervised label | Calibrated 1X2 probabilities and consistently scaled scoreline/tail distribution |
| Live Bayesian update | Current score/time, observed events, substitutions, red cards, shots, shots on target, possession, corners, proxy xG and pressure indicators | Updated remaining-goal rates and live scoreline probabilities |
| Post-match team learning | Final score residuals and final process statistics, opponent strength, comeback/lead-fragility evidence, red-card side and observed minute | Team attack/defence ratings, process profiles and discipline profiles |

Post-match outcomes and live events are never included in the pre-match lambda feature vector. For supervised learning, final goals are labels only.

## Missingness and reliability

- Every scalar pre-match feature is represented by a scaled value plus a missingness flag.
- A measured zero is different from an unavailable value.
- Schedule, lineup, attack-style, match-importance and injury features are gated by source availability.
- Injury feed absence adds uncertainty; it is not interpreted as a verified absence of injuries.
- Process-profile averages are updated only for observed dimensions, with per-dimension observation counts.
- Red-card learning is side-aware and time-aware. If the event feed has no clock, no minute is fabricated and a conservative unknown-time reliability is recorded.

## Model gates

- Residual ridge model: at least 300 chronological training examples plus 75 later validation examples, and at least 1% out-of-sample MSE improvement. Lambda adjustment remains bounded.
- 1X2 calibrator: at least 150 training examples plus 50 later validation examples, and at least 1% out-of-sample log-loss improvement. Hyperparameter selection uses training data only; the holdout is not used to tune the model.
- The probability calibrator trains only on raw v3 base forecasts. Already-calibrated forecasts are excluded to prevent recursive self-training.
- If a gate is not met, that model remains disabled and the base probability model continues unchanged.

## Current source limitations

The current provider integration does not expose structured weather, referee, or reliable match-importance fields for every fixture. These must remain unavailable until the provider supplies verifiable structured values; free-text narrative must not be silently converted into numeric model features.
