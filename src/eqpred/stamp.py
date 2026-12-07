from __future__ import annotations

from datetime import datetime

import pandas as pd


def utc_ts(value: datetime | str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def parse_utc(values) -> pd.Series:
    """Parse ISO-8601 stamps that may or may not include fractional seconds."""
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True)
    return pd.to_datetime(series, utc=True, format="mixed")


def merge_daily(left: pd.DataFrame, right: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Outer-join two daily frames on observed_at.

    A merged row is only known once every source on it is public, so it keeps
    the later available_at. A source missing that day does not hide the row.
    """
    lwork = left.copy()
    rwork = right.copy()
    if "observed_at" in lwork.columns:
        lwork["observed_at"] = parse_utc(lwork["observed_at"])
    if "observed_at" in rwork.columns:
        rwork["observed_at"] = parse_utc(rwork["observed_at"])
    keep = ["observed_at", *[c for c in columns if c in rwork.columns]]
    if "available_at" in rwork.columns:
        keep.append("available_at")
    out = lwork.merge(rwork[keep], on="observed_at", how="outer", suffixes=("", "_right"))
    for col in columns:
        rcol = f"{col}_right"
        if rcol in out.columns:
            if col in out.columns:
                out[col] = out[col].where(out[col].notna(), out.pop(rcol))
            else:
                out[col] = out.pop(rcol)
    if "available_at_right" in out.columns:
        mine = (
            parse_utc(out["available_at"])
            if "available_at" in lwork.columns
            else pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        )
        theirs = parse_utc(out.pop("available_at_right"))
        out["available_at"] = mine.where(theirs.isna() | (mine.notna() & (mine >= theirs)), theirs)
    elif "available_at" in out.columns:
        out["available_at"] = parse_utc(out["available_at"])
    return out
