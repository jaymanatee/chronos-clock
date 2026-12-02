"""French national electricity load (RTE éCO2mix): loading, calendar phases, windows, holidays."""
import holidays
import numpy as np
import pandas as pd

TZ = "Europe/Paris"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load_rte(*paths) -> pd.Series:
    """Hourly consumption (MW) from éCO2mix annual files, on a gap-free UTC index (gaps = NaN).

    The files use local clock time. On the spring change the skipped hour is padded with copied
    values, and on the autumn change the repeated hour appears once: both are dropped.
    """
    df = pd.concat(pd.read_csv(p, sep="\t", encoding="latin-1", index_col=False, low_memory=False) for p in paths)
    df["Consommation"] = pd.to_numeric(df["Consommation"], errors="coerce")       # "ND" -> NaN
    df = df.dropna(subset=["Consommation"])
    local = pd.to_datetime(df["Date"] + " " + df["Heures"])
    utc = local.dt.tz_localize(TZ, nonexistent="NaT", ambiguous="NaT").dt.tz_convert("UTC")
    s = pd.Series(df["Consommation"].values, index=utc).loc[lambda x: x.index.notna()]
    return s[~s.index.duplicated()].sort_index().resample("1h").mean().rename("load_mw")


def calendar_phases(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Daily and weekly phase in local wall-clock time, at the middle of each hour. Weekly 0 = Monday 00:00."""
    loc = index.tz_convert(TZ)
    hour = loc.hour.to_numpy() + 0.5
    return 2 * np.pi * hour / 24, 2 * np.pi * (loc.day_of_week.to_numpy() * 24 + hour) / 168


def make_windows(load: pd.Series, start: str, end: str, T: int = 512, H: int = 64, stride: int = 17):
    """Windows of T context + H future hours whose first hour falls in [start, end).

    A stride of 17 h (coprime with 24 and 168) makes window ends cycle through every hour of the week.
    Returns x [n, T+H] (float32, NaN where missing), the UTC timestamps [n, T+H],
    and the daily / weekly phases [n, T+H].
    """
    s = load[start:end]
    first = np.arange(0, len(s) - (T + H) + 1, stride)
    idx = np.stack([s.index[i:i + T + H] for i in first])
    x = np.stack([s.values[i:i + T + H] for i in first]).astype(np.float32)
    daily, weekly = calendar_phases(pd.DatetimeIndex(idx.ravel()))
    return x, idx, daily.reshape(x.shape), weekly.reshape(x.shape)


def window_ending(load: pd.Series, end_local: str, T: int = 512, H: int = 64):
    """One window whose context ends with the hour starting at end_local (local time).

    Returns x [T+H] and the UTC timestamps of the context [T]. Raises KeyError / ValueError
    if the series doesn't cover it.
    """
    i = load.index.get_loc(pd.Timestamp(end_local, tz=TZ).tz_convert("UTC")) + 1
    if i - T < 0 or i + H > len(load):
        raise ValueError(f"not enough data around {end_local}")
    return load.values[i - T:i + H].astype(np.float32), load.index[i - T:i]


def french_holidays(load: pd.Series) -> pd.DataFrame:
    """French public holidays inside the series' range: index = date, columns name, weekday (Mon..Sun)."""
    first, last = load.index[0].tz_convert(TZ).date(), load.index[-1].tz_convert(TZ).date()
    hol = pd.Series(holidays.France(years=range(first.year, last.year + 1))).sort_index()
    hol = hol[(hol.index >= first) & (hol.index <= last)]
    return pd.DataFrame({"name": hol, "weekday": [DAYS[d.weekday()] for d in hol.index]})


def normalise(x: np.ndarray, T: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Per-window standardisation by the context's mean and std, as the model does. Returns (z, std)."""
    mu = np.nanmean(x[..., :T], -1, keepdims=True)
    sd = np.nanstd(x[..., :T], -1, keepdims=True)
    return (x - mu) / sd, sd
