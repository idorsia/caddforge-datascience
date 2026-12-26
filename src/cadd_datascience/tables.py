"""Publish portable numeric series from the scientific plotting calls."""

from __future__ import annotations

import csv
import math
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

HISTOGRAM = ("scale", "left", "right", "count")
QUANTILES = ("scale", "theoretical", "observed")
SCATTER = ("source_row", "x", "y", "color")


def finite_values(values: dict[str, Any]) -> dict[str, Any]:
    """Keep unavailable statistics distinct from zero in strict JSON."""
    return {
        k: finite_values(v)
        if isinstance(v, dict)
        else None
        if isinstance(v, float) and not math.isfinite(v)
        else v
        for k, v in values.items()
    }


def scatter_series(
    path: Path, frame: pd.DataFrame, x: str, y: str, color: str | None
) -> None:
    """Export raw axis values in input order using one-based parsed row positions."""
    pd.DataFrame(
        dict(
            zip(
                SCATTER,
                (frame.index + 1, frame[x], frame[y], frame[color] if color else None),
                strict=True,
            )
        )
    ).to_csv(path, index=False)


def write_series(directory: Path, plotted: list[tuple[str, Any, Any]]) -> None:
    """Serialize exact Matplotlib histogram edges and SciPy probability plot pairs."""
    with (
        (directory / "histogram.csv").open("w", newline="", encoding="utf-8") as hist,
        (directory / "quantiles.csv").open("w", newline="", encoding="utf-8") as qq,
    ):
        bins = csv.writer(hist)
        pairs = csv.writer(qq)
        bins.writerow(HISTOGRAM)
        pairs.writerow(QUANTILES)
        for scale, histogram, quantiles in plotted:
            counts, edges, _ = histogram
            bins.writerows(
                (scale, left, right, int(n))
                for left, right, n in zip(edges[:-1], edges[1:], counts, strict=True)
            )
            theoretical, observed = quantiles
            pairs.writerows(
                (scale, x, y) for x, y in zip(theoretical, observed, strict=True)
            )


DIAGNOSTICS = ("scale", "section", "statistic", "value")


def write_diagnostics(path: Path, report: dict[str, Any]) -> None:
    """Retain summaries and tests, including reasons for unavailable estimates."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(DIAGNOSTICS)
        for key, scale in (("raw", "raw"), ("log_positive", "ln_positive")):
            for section, measurements in report[key].items():
                if measurements:
                    writer.writerows(
                        (scale, section, k, v) for k, v in measurements.items()
                    )


def scalar_metrics(values: dict[str, Any]) -> dict[str, float | int | str]:
    """Only publish available finite scalar metrics."""
    return {k: v for k, v in finite_values(values).items() if v is not None}


def read_table(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Reject implicit index inference and truncation before assigning row numbers."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.ParserWarning)
        try:
            return pd.read_csv(path, index_col=False, **kwargs)
        except pd.errors.ParserWarning as exc:
            raise ValueError(
                "CSV fields do not match the header or parser settings"
            ) from exc
