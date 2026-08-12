# Experiment 1: Regime-Specific Cryptocurrency Behavioral DRL

## Paper FCR targets (A2C)

| Regime | LA (paper) | OC (paper) | Neutral (paper) |
|--------|-----------|-----------|----------------|
| low_width_range_bound | 1.313 | 1.105 | 1.107 |
| trending | 1.328 | 2.176 | 1.728 |
| high_width_range_bound | 0.843 | 0.715 | 0.659 |
| total_period | 1.552 | 1.13 | 1.571 |

## Computed Results

### low_width_range_bound

| Agent | Mode | FCR | AR | Sharpe | Vol | MDD |
|-------|------|-----|----|--------|-----|-----|
| A2C | neutral | -0.107 | -0.296 | -0.120 | 0.693 | -0.482 |
| A2C | loss_aversion | -0.108 | -0.299 | -0.354 | 0.545 | -0.396 |
| A2C | overconfidence | -0.130 | -0.352 | -0.015 | 0.855 | -0.566 |
| A3C | neutral | -0.107 | -0.296 | -0.120 | 0.693 | -0.482 |
| A3C | loss_aversion | -0.108 | -0.299 | -0.354 | 0.545 | -0.396 |
| A3C | overconfidence | -0.130 | -0.352 | -0.015 | 0.855 | -0.566 |
| DDPG | neutral | -0.107 | -0.296 | -0.120 | 0.693 | -0.482 |
| DDPG | loss_aversion | -0.108 | -0.299 | -0.354 | 0.545 | -0.396 |
| DDPG | overconfidence | -0.130 | -0.352 | -0.015 | 0.855 | -0.566 |

### trending

| Agent | Mode | FCR | AR | Sharpe | Vol | MDD |
|-------|------|-----|----|--------|-----|-----|
| A2C | neutral | 0.975 | 15.652 | 4.103 | 0.758 | -0.211 |
| A2C | loss_aversion | 0.774 | 9.675 | 3.867 | 0.673 | -0.199 |
| A2C | overconfidence | 1.173 | 23.697 | 4.176 | 0.860 | -0.237 |
| A3C | neutral | 0.975 | 15.652 | 4.103 | 0.758 | -0.211 |
| A3C | loss_aversion | 0.774 | 9.675 | 3.867 | 0.673 | -0.199 |
| A3C | overconfidence | 1.173 | 23.697 | 4.176 | 0.860 | -0.237 |
| DDPG | neutral | 0.975 | 15.652 | 4.103 | 0.758 | -0.211 |
| DDPG | loss_aversion | 0.774 | 9.675 | 3.867 | 0.673 | -0.199 |
| DDPG | overconfidence | 1.173 | 23.697 | 4.176 | 0.860 | -0.237 |

### high_width_range_bound

| Agent | Mode | FCR | AR | Sharpe | Vol | MDD |
|-------|------|-----|----|--------|-----|-----|
| A2C | neutral | -0.361 | -0.663 | -1.082 | 0.741 | -0.551 |
| A2C | loss_aversion | -0.281 | -0.550 | -1.216 | 0.536 | -0.439 |
| A2C | overconfidence | -0.426 | -0.740 | -1.039 | 0.894 | -0.626 |
| A3C | neutral | -0.361 | -0.663 | -1.082 | 0.741 | -0.551 |
| A3C | loss_aversion | -0.281 | -0.550 | -1.216 | 0.536 | -0.439 |
| A3C | overconfidence | -0.426 | -0.740 | -1.039 | 0.894 | -0.626 |
| DDPG | neutral | -0.361 | -0.663 | -1.082 | 0.741 | -0.551 |
| DDPG | loss_aversion | -0.281 | -0.550 | -1.216 | 0.536 | -0.439 |
| DDPG | overconfidence | -0.426 | -0.740 | -1.039 | 0.894 | -0.626 |

### total_period

| Agent | Mode | FCR | AR | Sharpe | Vol | MDD |
|-------|------|-----|----|--------|-----|-----|
| A2C | neutral | -0.307 | -0.356 | -0.383 | 0.628 | -0.401 |
| A2C | loss_aversion | -0.271 | -0.315 | -0.579 | 0.465 | -0.332 |
| A2C | overconfidence | -0.364 | -0.419 | -0.385 | 0.723 | -0.455 |
| A3C | neutral | -0.307 | -0.356 | -0.383 | 0.628 | -0.401 |
| A3C | loss_aversion | -0.271 | -0.315 | -0.579 | 0.465 | -0.332 |
| A3C | overconfidence | -0.364 | -0.419 | -0.385 | 0.723 | -0.455 |
| DDPG | neutral | -0.307 | -0.356 | -0.383 | 0.628 | -0.401 |
| DDPG | loss_aversion | -0.271 | -0.315 | -0.579 | 0.465 | -0.332 |
| DDPG | overconfidence | -0.364 | -0.419 | -0.385 | 0.723 | -0.455 |
