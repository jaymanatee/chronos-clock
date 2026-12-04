# chronos-clock

**The internal clock of a forecasting foundation model.**

📄 **[Read the report (PDF, 8 pages)](report/chronos_clock_report.pdf)**

[Chronos-Bolt](https://huggingface.co/amazon/chronos-bolt-small) forecasts time series it has never seen, from numbers alone: no timestamps, no calendar. To forecast electricity demand it still has to know, in some sense, that it is Tuesday at 6 pm. This project finds where it keeps that knowledge, what shape it has, shows the forecast depends on it, and uses it to fix holiday forecasts.

## Results

**1. The encoder builds a weekly clock.** A single 16-hour patch can't show the day of the week. A linear probe on the model's tokens can, from the first encoder block on, to within about 2 h (synthetic data) or 4 h (French electricity load, on months the probe never saw). An untrained copy of the model never gets beyond the single-patch level.

| weekly phase, probe score (error) | raw patch | layer 1 | encoder output | untrained |
|---|---|---|---|---|
| synthetic | 0.56 (±19 h) | 0.96 (±4 h) | 0.99 (±2 h) | 0.59 (±17 h) |
| French load | 0.35 (±24 h) | 0.85 (±9 h) | 0.95 (±4 h) | 0.49 (±19 h) |

**2. Its shape follows the week.** On synthetic data, where daily and weekly cycles are independent sine waves, the two clocks form a **torus**: two loops and a cavity in the model's own coordinates (persistent homology), absent in the untrained model and under shuffled labels. On real load the geometry follows how real weeks look: daily rings for each kind of day (Tuesday–Friday together, Monday, Saturday, Sunday), with the finer position in the week in the next few directions.

**3. The forecast reads it.** Rotating the synthetic weekly clock by 42 h makes the forecast shift as if it were 42 h later (slope 0.93, corr 0.93 at layer 5), without moving the time of day; random planes do nothing. On real data, mean-shift steering by +k days matches the intended day-k change (corr 0.92–0.94), and each edit matches its own target best.

**4. Setting the clock fixes holiday forecasts.** The model forecasts a public holiday as an ordinary weekday. Shifting its clock so that "tomorrow" is a weekend day cuts the error on the holiday by a median **71%** (better on 36/36 holidays), and beats copying last Sunday's load; steering to an ordinary weekday doesn't help.

| | |
|---|---|
| ![probes](results/04_probe_scores.png) | ![steering](results/03_weekly_example.png) |
| ![specificity](results/04_steering_specificity.png) | ![holidays](results/05_holiday_steering.png) |

Takens' theorem guarantees the information is *in* the input history; the findings are about how this model extracts it, where, in what shape, and that the forecast depends on it.

## Notebooks

| | question |
|---|---|
| `01_explore_model` | What does the model compute? The daily ring, inherited from the input |
| `02_phase_probing` | Synthetic: where are the daily and weekly phases, and what shape (probes, homology)? |
| `03_steering` | Synthetic: does rotating the clocks move the forecast? |
| `04_real_data` | French load: probes, weekday errors, geometry, context length, steering |
| `05_holidays` | Reading the clock around holidays, and setting it to forecast them |

Each notebook ends with its takeaways and writes its tables and figures to `results/` with its number as prefix.

## Package (`src/chronos_clock`)

| module | |
|---|---|
| `model` | load the model, capture the residual stream per layer, edit it mid-forward-pass |
| `synthetic` | series with a known daily and weekly phase |
| `data` | RTE éCO2mix loading, calendar phases, windows, French holidays |
| `probes` | linear phase probes and scores |
| `geometry` | phase planes and rotations, persistent homology of (hour, day) cells |
| `steering` | (day, hour) cell means, day-shift edits, forecast phase |

## Reproduce

```bash
uv sync
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('amazon/chronos-bolt-small', local_dir='models/chronos-bolt-small')"
```

Real data (if not already included): download the national annual files (2023, 2024, 2025 *définitif*, and the current-year *en cours consolidé*) from [RTE éCO2mix](https://www.rte-france.com/en/data-publications/eco2mix/download-indicators) into `data/raw/rte/`. Then run the notebooks in order. Everything runs on CPU in a few minutes per notebook.
