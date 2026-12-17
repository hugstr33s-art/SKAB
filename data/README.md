# Dataset layout

The SKAB v0.9 data directory contains 35 CSV files: 34 experiment recordings
and one anomaly-free baseline.

| Directory | Files | Contents |
| --- | ---: | --- |
| `anomaly-free/` | 1 | Normal-mode baseline recording |
| `other/` | 14 | Other testbed experiments, including simulated leaks, rotor imbalance, water-level changes, cavitation, and temperature changes |
| `valve1/` | 16 | Experiments closing the valve at the pump inlet |
| `valve2/` | 4 | Experiments closing the valve at the pump outlet |

Each CSV is a multivariate time series from the testbed. See the [main
README](../README.md#datasets) for the column descriptions and benchmark
context.
