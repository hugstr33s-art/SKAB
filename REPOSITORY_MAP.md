# Repository map

This fork preserves the SKAB v0.9 benchmark data and baseline algorithm
implementations, and adds a zero-training Astrarium v2.3.0 benchmark.

| Path | Role |
| --- | --- |
| `core/` | Baseline anomaly-detection algorithms and the Astrarium reproduction benchmark |
| `data/` | SKAB v0.9 experiment recordings and anomaly-free baseline; see `data/README.md` for counts |
| `docs/` | Project contribution guidance and figures |
| `notebooks/` | Jupyter implementations and walkthroughs for benchmark algorithms |
| `results/` | Serialized result artifacts for baseline algorithms |
| `README.md` | Dataset context, leaderboard, reproduction commands, and installation |
| `pyproject.toml` / `poetry.lock` | Poetry project configuration and pinned dependency resolution |

The upstream SKAB corpus version (**v0.9**) is distinct from this fork's added
Astrarium benchmark, which targets the Chronostic Astrarium **v2.3.0** release.
