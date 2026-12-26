"""Workflow and config for interactive CSV scatter plotting."""

from __future__ import annotations

import base64
import json
import logging
from io import BytesIO
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from bokeh.io import save
from bokeh.layouts import column, row
from bokeh.models import (
    BasicTicker,
    ColumnDataSource,
    ColorBar,
    CustomJS,
    Div,
    HoverTool,
    LinearColorMapper,
    Slider,
    Span,
    TextInput,
)
from bokeh.palettes import (
    Blues8,
    Inferno256,
    Magma256,
    Plasma256,
    Turbo256,
    Viridis256,
    cividis,
)
from bokeh.plotting import figure
from pydantic import Field, field_validator, model_validator

from caddforge.config import BaseConfig
from caddforge.core.execution import default_run_directory
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

from ..tables import read_table, scalar_metrics, scatter_series

logger = logging.getLogger(__name__)


class CsvScatterConfig(BaseConfig):
    """Validated configuration for interactive CSV scatter plotting."""

    csv_path: Path = Field(..., description="Path to the input CSV/TSV file.")
    x_column: str = Field(..., description="Column to plot on the x-axis.")
    y_column: str = Field(..., description="Column to plot on the y-axis.")
    color_column: str | None = Field(
        default=None,
        description="Optional numeric column used for color mapping.",
    )
    smiles_column: str | None = Field(
        default=None,
        description="Optional column containing SMILES to render hover molecule depictions.",
    )
    id_column: str | None = Field(
        default=None,
        description="Optional identifier column to display in hover tooltips.",
    )
    hover_columns: list[str] = Field(
        default_factory=list,
        description="Additional columns to show in hover tooltips (strings are rendered as-is).",
    )
    x_scale: Literal["linear", "log"] = Field(
        default="linear", description="Scale to use for the x-axis."
    )
    y_scale: Literal["linear", "log"] = Field(
        default="linear", description="Scale to use for the y-axis."
    )
    invert_color_scale: bool = Field(
        default=False,
        description="Reverse the colormap when color_column is provided.",
    )
    palette: Literal[
        "viridis", "plasma", "inferno", "magma", "cividis", "turbo", "blues"
    ] = Field(default="viridis", description="Colormap for the color dimension.")
    point_size: float = Field(default=9.0, gt=0, description="Marker size.")
    alpha: float = Field(default=0.8, ge=0, le=1, description="Point transparency.")
    point_color: str = Field(
        default="#1f77b4", description="Color for points without a color column."
    )
    title: str | None = Field(default=None, description="Optional plot title.")
    x_label: str | None = Field(default=None, description="Custom x-axis label.")
    y_label: str | None = Field(default=None, description="Custom y-axis label.")
    colorbar_label: str | None = Field(default=None, description="Label for the colorbar.")
    grid: bool = Field(default=True, description="Draw a grid behind the scatter points.")
    thresholds_enabled: bool = Field(
        default=True,
        description="Enable interactive threshold sliders and a live confusion matrix.",
    )
    x_threshold: float | None = Field(
        default=None,
        description="Optional fixed initial x-threshold (defaults to median of valid values).",
    )
    y_threshold: float | None = Field(
        default=None,
        description="Optional fixed initial y-threshold (defaults to median of valid values).",
    )
    x_positive_direction: Literal["low", "high"] = Field(
        default="low",
        description=(
            "Which side of the x-threshold counts as positive for the confusion matrix "
            '(low means "x <= threshold", high means "x >= threshold").'
        ),
    )
    y_positive_direction: Literal["low", "high"] = Field(
        default="high",
        description=(
            "Which side of the y-threshold counts as positive for the confusion matrix "
            '(low means "y <= threshold", high means "y >= threshold").'
        ),
    )
    csv_sep: str | None = Field(
        default=None,
        description="Delimiter override for pandas.read_csv (None enables auto-detection).",
    )
    csv_encoding: str = Field(default="utf-8", description="Encoding for the CSV file.")
    drop_na: bool = Field(
        default=True,
        description="Drop rows with missing values in the selected columns before plotting.",
    )
    export_filtered_data: bool = Field(
        default=True,
        description="Write the filtered/typed rows that were actually plotted to CSV.",
    )
    output_filename: str = Field(
        default="scatter.html",
        description="Filename for the generated interactive plot (placed in results/).",
    )

    @field_validator("output_filename")
    @classmethod
    def _distinct_plot(cls, value: str) -> str:
        if Path(value).name in {"filtered_data.csv", "scatter_series.csv", "results.json", "result_record.json"}:
            raise ValueError("Plot filename conflicts with a reserved result")
        return value

    @field_validator("hover_columns", mode="before")
    @classmethod
    def _normalize_hover(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return list(value)

    @model_validator(mode="after")
    def _validate_path(self) -> "CsvScatterConfig":
        if not self.csv_path:
            raise ValueError("csv_path is required.")
        if not self.csv_path.exists():
            raise ValueError(f"CSV file not found: {self.csv_path}")
        if self.csv_path.is_dir():
            raise ValueError(f"csv_path points to a directory, expected a file: {self.csv_path}")
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        example = super().example_dict()
        example.update(
            {
                "csv_path": "data.csv",
                "x_column": "dG_tr_calc",
                "y_column": "pappab",
                "color_column": "efflux_ratio",
                "smiles_column": "smiles",
                "id_column": "idor_no",
                "hover_columns": ["compute_time"],
                "x_scale": "linear",
                "y_scale": "log",
                "invert_color_scale": False,
                "palette": "viridis",
                "point_size": 9.0,
                "alpha": 0.8,
                "x_positive_direction": "low",
                "y_positive_direction": "high",
                "grid": True,
                "output_filename": "scatter.html",
            }
        )
        return example


class CsvScatterWorkflow(Workflow):
    """Workflow that builds an interactive scatter plot from CSV data."""

    tool_name = "csv-scatter"
    section = "datascience"

    def __init__(self, config: CsvScatterConfig, **_compat):
        self.config = config

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        return default_run_directory("runs", job_id)

    def prepare_job(self) -> Job:
        """Build a job object with metadata and persisted config."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "section": self.section,
            "csv_path": str(self.config.csv_path),
            "x_column": self.config.x_column,
            "y_column": self.config.y_column,
            "color_column": self.config.color_column,
        }

        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata=metadata,
        )
        self._write_config(run_dir)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def _write_config(self, run_dir: Path) -> None:
        config_path = run_dir / "config.json"
        config_path.write_text(
            json.dumps(self.config.model_dump(), indent=2, default=str),
            encoding="utf-8",
        )

    def _configure_logging(self, run_dir: Path) -> None:
        log_path = run_dir / "stdout.log"
        handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)

        tool_logger = logging.getLogger("cadd_datascience.csv_scatter")
        tool_logger.setLevel(logging.INFO)
        tool_logger.handlers.clear()
        tool_logger.addHandler(handler)
        tool_logger.propagate = False

    def _load_dataframe(self) -> pd.DataFrame:
        """Load CSV/TSV data with optional delimiter detection."""
        read_kwargs: dict[str, Any] = {"encoding": self.config.csv_encoding}
        if self.config.csv_sep is None:
            # A delimiter sniffer can mistake a letter in a single header for a separator.
            if self.config.x_column == self.config.y_column and list(
                read_table(self.config.csv_path, nrows=0, **read_kwargs).columns
            ) == [self.config.x_column]:
                read_kwargs["sep"] = ","
            else:
                read_kwargs.update({"sep": None, "engine": "python"})
        else:
            read_kwargs["sep"] = self.config.csv_sep
        return read_table(self.config.csv_path, **read_kwargs)

    def _select_and_clean_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        """Return a filtered dataframe limited to required columns and cleaned."""
        required = [self.config.x_column, self.config.y_column]
        optional = [self.config.color_column, self.config.smiles_column, self.config.id_column]
        optional = [col for col in optional if col]
        required_for_export = required + optional + (self.config.hover_columns or [])

        required_for_export = list(dict.fromkeys(required_for_export))
        missing = [col for col in required_for_export if col not in df.columns]
        if missing:
            raise ValueError(f"Columns not found in CSV: {missing}")

        filtered = df[required_for_export].copy()

        # Numeric coercion for axes and color
        filtered[self.config.x_column] = pd.to_numeric(filtered[self.config.x_column], errors="coerce")
        filtered[self.config.y_column] = pd.to_numeric(filtered[self.config.y_column], errors="coerce")
        if self.config.color_column:
            filtered[self.config.color_column] = pd.to_numeric(
                filtered[self.config.color_column], errors="coerce"
            )

        drops: dict[str, int] = {}
        before = len(filtered)
        if self.config.drop_na:
            filtered = filtered.dropna(subset=[c for c in [self.config.x_column, self.config.y_column]])
        drops["dropped_missing"] = before - len(filtered)

        log_mask = pd.Series(True, index=filtered.index)
        if self.config.x_scale == "log":
            log_mask &= filtered[self.config.x_column] > 0
        if self.config.y_scale == "log":
            log_mask &= filtered[self.config.y_column] > 0
        after_na = len(filtered)
        filtered = filtered[log_mask]
        drops["dropped_non_positive_for_log"] = after_na - len(filtered)

        if filtered.empty:
            raise ValueError("No rows left to plot after cleaning and log-scale filtering.")

        return filtered, drops

    def _maybe_add_smiles_images(self, df: pd.DataFrame) -> pd.DataFrame:
        """Render RDKit depictions if a SMILES column is provided and RDKit is available."""
        if not self.config.smiles_column or self.config.smiles_column not in df.columns:
            return df

        try:
            from rdkit import Chem
            from rdkit.Chem import Draw
        except Exception as exc:  # pragma: no cover - optional dependency
            logger.warning("RDKit not available; skipping SMILES rendering (%s)", exc)
            return df

        def to_img(smiles: str | float) -> str | None:
            if not isinstance(smiles, str):
                return None
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            img = Draw.MolToImage(mol, size=(220, 220))
            buf = BytesIO()
            img.save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/png;base64,{encoded}"

        df = df.copy()
        df["__img"] = df[self.config.smiles_column].apply(to_img)
        return df

    def _palette(self):
        palettes = {
            "viridis": Viridis256,
            "plasma": Plasma256,
            "inferno": Inferno256,
            "magma": Magma256,
            "cividis": cividis(256),
            "turbo": Turbo256,
            "blues": Blues8,
        }
        cmap = palettes.get(self.config.palette, Viridis256)
        if self.config.invert_color_scale:
            cmap = list(reversed(cmap))
        return cmap

    def _build_hover_tooltips(self, df: pd.DataFrame) -> str:
        """Create HTML tooltip template."""
        lines = []
        if self.config.id_column and self.config.id_column in df.columns:
            lines.append(f"<b>{self.config.id_column}:</b> @{self.config.id_column}")
        lines.append(f"<b>{self.config.x_column}:</b> @{self.config.x_column}")
        lines.append(f"<b>{self.config.y_column}:</b> @{self.config.y_column}")
        if self.config.color_column and self.config.color_column in df.columns:
            lines.append(f"<b>{self.config.color_column}:</b> @{self.config.color_column}")
        for col in self.config.hover_columns:
            if col in df.columns:
                lines.append(f"<b>{col}:</b> @{col}")

        tooltip_html = "<div style='font-size: 12px;'>"
        tooltip_html += "<br>".join(lines)
        tooltip_html += "</div>"

        if "__img" in df.columns:
            tooltip_html += (
                "<div style='margin-top:8px;'>"
                "<img src='@__img' alt='molecule' width='220' style='border:2px solid #ccc;'/>"
                "</div>"
            )
        return tooltip_html

    def _compute_metrics(self, df: pd.DataFrame) -> tuple[dict[str, float | int | str], str]:
        """Compute summary metrics (counts, correlations, simple regression) and render HTML."""
        x = df[self.config.x_column].to_numpy(dtype=float)
        y = df[self.config.y_column].to_numpy(dtype=float)

        def _finite_pairs(arr_x, arr_y, positive_y_only: bool = False):
            mask = np.isfinite(arr_x) & np.isfinite(arr_y)
            if positive_y_only:
                mask &= arr_y > 0
            return arr_x[mask], arr_y[mask]

        def _corr(arr_x, arr_y) -> float:
            if arr_x.size < 2 or np.all(arr_x == arr_x[0]) or np.all(arr_y == arr_y[0]):
                return float("nan")
            return float(np.corrcoef(arr_x, arr_y)[0, 1])

        def _ols(arr_x, arr_y) -> tuple[float, float, float, float]:
            if arr_x.size < 2 or np.all(arr_x == arr_x[0]):
                return float("nan"), float("nan"), float("nan"), float("nan")
            slope, intercept = np.polyfit(arr_x, arr_y, 1)
            y_pred = slope * arr_x + intercept
            ss_res = float(np.sum((arr_y - y_pred) ** 2))
            ss_tot = float(np.sum((arr_y - np.mean(arr_y)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else float("nan")
            rmse = float(np.sqrt(np.mean((arr_y - y_pred) ** 2)))
            return float(slope), float(intercept), float(r2), float(rmse)

        def _identity(arr_x, arr_y, *, reference: str) -> tuple[float, float]:
            """R²/RMSE relative to the identity line y=x.

            This is the typical definition used for prediction metrics when x is
            ground truth and y is predicted. The RMSE is symmetric, but R² depends
            on which axis is treated as the "reference" (denominator variance).
            """
            if arr_x.size < 2:
                return float("nan"), float("nan")
            ss_res = float(np.sum((arr_y - arr_x) ** 2))
            if reference == "x":
                denom = arr_x
            elif reference == "y":
                denom = arr_y
            else:
                raise ValueError("reference must be 'x' or 'y'")
            ss_tot = float(np.sum((denom - np.mean(denom)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else float("nan")
            rmse = float(np.sqrt(np.mean((arr_y - arr_x) ** 2)))
            return r2, rmse

        x_valid, y_valid = _finite_pairs(x, y)
        pearson_raw = _corr(x_valid, y_valid)
        ols_slope, ols_intercept, r2_ols, rmse_ols = _ols(x_valid, y_valid)
        r2_identity_xref, rmse_identity = _identity(x_valid, y_valid, reference="x")
        r2_identity_yref, _rmse_identity_same = _identity(x_valid, y_valid, reference="y")

        x_log, y_log = _finite_pairs(x, y, positive_y_only=True)
        y_log = np.log10(y_log) if y_log.size else y_log
        pearson_logy = _corr(x_log, y_log)
        _ols_slope_log, _ols_intercept_log, r2_ols_logy, rmse_ols_logy = _ols(x_log, y_log)

        # Identity metrics in log space (requires both x and y > 0)
        positive = (x_valid > 0) & (y_valid > 0)
        x_pos, y_pos = x_valid[positive], y_valid[positive]
        x_log10 = np.log10(x_pos) if x_pos.size else x_pos
        y_log10 = np.log10(y_pos) if y_pos.size else y_pos
        r2_identity_log_xref, rmse_identity_log = _identity(x_log10, y_log10, reference="x")
        r2_identity_log_yref, _rmse_identity_log_same = _identity(x_log10, y_log10, reference="y")

        metrics: dict[str, float | int | str] = {
            "rows_plotted": len(df),
            "pearson_xy": pearson_raw,
            # OLS fit of y ~ a*x + b ("best fit line")
            "ols_slope": ols_slope,
            "ols_intercept": ols_intercept,
            "r2_ols": r2_ols,
            "rmse_ols": rmse_ols,
            # Backwards compatible aliases (historical names)
            "r2_xy": r2_ols,
            "rmse_xy": rmse_ols,
            # Identity-line prediction metrics.
            # Backwards compatible: r2_identity uses x as the reference axis.
            "r2_identity": r2_identity_xref,
            "r2_identity_yref": r2_identity_yref,
            "rmse_identity": rmse_identity,
        }
        if not np.isnan(pearson_logy):
            metrics["pearson_x_logy"] = pearson_logy
        if not np.isnan(r2_ols_logy):
            metrics["r2_ols_log10"] = r2_ols_logy
            metrics["rmse_ols_log10"] = rmse_ols_logy
            # Backwards compatible aliases (historical names)
            metrics["r2_x_logy"] = r2_ols_logy
            metrics["rmse_x_logy"] = rmse_ols_logy
        if not np.isnan(r2_identity_log_xref):
            metrics["r2_identity_log10"] = r2_identity_log_xref
            metrics["r2_identity_log10_yref"] = r2_identity_log_yref
            metrics["rmse_identity_log10"] = rmse_identity_log

        def fmt(val: float) -> str:
            return "n/a" if val is None or np.isnan(val) else f"{val:.3f}"

        metrics_lines = [
            f"<li>Rows plotted: <b>{len(df)}</b></li>",
            f"<li>Pearson(x, y): <b>{fmt(pearson_raw)}</b></li>",
            f"<li>OLS fit (y ~ a·x + b): R² <b>{fmt(r2_ols)}</b> | RMSE <b>{fmt(rmse_ols)}</b> | slope <b>{fmt(ols_slope)}</b> | intercept <b>{fmt(ols_intercept)}</b></li>",
            f"<li>R²(y = x) (ref=x): <b>{fmt(r2_identity_xref)}</b> | RMSE: <b>{fmt(rmse_identity)}</b></li>",
            f"<li>R²(y = x) (ref=y): <b>{fmt(r2_identity_yref)}</b> | RMSE: <b>{fmt(rmse_identity)}</b></li>",
        ]
        if not np.isnan(pearson_logy):
            metrics_lines.append(f"<li>Pearson(x, log10(y)): <b>{fmt(pearson_logy)}</b></li>")
        if not np.isnan(r2_ols_logy):
            metrics_lines.append(
                f"<li>OLS fit (log10(y) ~ a·x + b): R² <b>{fmt(r2_ols_logy)}</b> | RMSE <b>{fmt(rmse_ols_logy)}</b></li>"
            )
        if not np.isnan(r2_identity_log_xref):
            metrics_lines.append(
                f"<li>R²(log10(y) = log10(x)) (ref=x): <b>{fmt(r2_identity_log_xref)}</b> | RMSE: <b>{fmt(rmse_identity_log)}</b></li>"
            )
        if not np.isnan(r2_identity_log_yref):
            metrics_lines.append(
                f"<li>R²(log10(y) = log10(x)) (ref=y): <b>{fmt(r2_identity_log_yref)}</b> | RMSE: <b>{fmt(rmse_identity_log)}</b></li>"
            )

        metrics_html = "<h3>Performance metrics</h3><ul>" + "".join(metrics_lines) + "</ul>"
        return metrics, metrics_html

    def _compute_thresholds(self, df: pd.DataFrame) -> tuple[float, float, dict[str, float]]:
        x_vals = df[self.config.x_column].to_numpy(dtype=float)
        y_vals = df[self.config.y_column].to_numpy(dtype=float)
        x_thr = float(self.config.x_threshold) if self.config.x_threshold is not None else float(
            np.nanmedian(x_vals)
        )
        y_thr = float(self.config.y_threshold) if self.config.y_threshold is not None else float(
            np.nanmedian(y_vals)
        )
        x_min = float(np.nanmin(x_vals))
        x_max = float(np.nanmax(x_vals))
        y_min = float(np.nanmin(y_vals))
        y_max = float(np.nanmax(y_vals))
        # Equal slider limits are invalid in Bokeh. Keep thresholds and data unchanged.
        if x_min == x_max:
            padding = max(1.0, abs(x_min) * 0.01)
            x_min -= padding
            x_max += padding
        if y_min == y_max:
            padding = max(1.0, abs(y_min) * 0.01)
            y_min -= padding
            y_max += padding
        return x_thr, y_thr, {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max}

    def _build_interactive_layout(self, df: pd.DataFrame, results_dir: Path, metrics_html: str) -> Path:
        """Create and save the interactive scatter plot using Bokeh."""
        df = self._maybe_add_smiles_images(df)

        color_col = self.config.color_column
        if color_col and color_col in df.columns:
            df_with_color = df[df[color_col].notna()].copy()
            df_without_color = df[df[color_col].isna()].copy()
        else:
            df_with_color = pd.DataFrame(columns=df.columns)
            df_without_color = df.copy()

        source_with_color = ColumnDataSource(df_with_color)
        source_without_color = ColumnDataSource(df_without_color)
        source_all = ColumnDataSource(df[list(dict.fromkeys((self.config.x_column, self.config.y_column)))])

        axis_type_x = "log" if self.config.x_scale == "log" else "linear"
        axis_type_y = "log" if self.config.y_scale == "log" else "linear"

        p = figure(
            width=950,
            height=650,
            tools="pan,wheel_zoom,box_zoom,reset,save",
            x_axis_label=self.config.x_label or self.config.x_column,
            y_axis_label=self.config.y_label or self.config.y_column,
            x_axis_type=axis_type_x,
            y_axis_type=axis_type_y,
            title=self.config.title or "Interactive scatter plot",
        )

        if self.config.grid:
            p.grid.visible = True
            for grid in p.grid:
                grid.grid_line_alpha = 0.35

        renderers = []
        if not df_with_color.empty:
            palette = self._palette()
            mapper = LinearColorMapper(
                palette=palette,
                low=float(df_with_color[color_col].min()),
                high=float(df_with_color[color_col].max()),
                nan_color="gray",
            )
            glyph_with = p.scatter(
                x=self.config.x_column,
                y=self.config.y_column,
                source=source_with_color,
                marker="circle",
                size=self.config.point_size,
                line_color=None,
                fill_alpha=self.config.alpha,
                fill_color={"field": color_col, "transform": mapper},
            )
            renderers.append(glyph_with)
            colorbar = ColorBar(
                color_mapper=mapper,
                label_standoff=8,
                ticker=BasicTicker(desired_num_ticks=10),
                location=(0, 0),
                title=self.config.colorbar_label or color_col,
            )
            p.add_layout(colorbar, "right")

        if not df_without_color.empty:
            glyph_plain = p.scatter(
                x=self.config.x_column,
                y=self.config.y_column,
                source=source_without_color,
                marker="circle",
                size=self.config.point_size,
                line_color=None,
                fill_alpha=self.config.alpha,
                color=self.config.point_color,
            )
            renderers.append(glyph_plain)

        tooltip_html = self._build_hover_tooltips(df)
        p.add_tools(
            HoverTool(
                tooltips=tooltip_html,
                renderers=renderers if renderers else None,
                mode="mouse",
            )
        )

        controls = []
        confusion_div = Div(text="", width=350)

        if self.config.thresholds_enabled:
            x_thr, y_thr, bounds = self._compute_thresholds(df)
            x_span = Span(location=x_thr, dimension="height", line_color="black", line_width=2, line_dash="dashed")
            y_span = Span(location=y_thr, dimension="width", line_color="black", line_width=2, line_dash="dashed")
            p.add_layout(x_span)
            p.add_layout(y_span)

            x_slider = Slider(
                title=f"x threshold ({self.config.x_column})",
                start=bounds["x_min"],
                end=bounds["x_max"],
                step=(bounds["x_max"] - bounds["x_min"]) / 100.0 if bounds["x_max"] > bounds["x_min"] else 1.0,
                value=x_thr,
                width=260,
            )
            y_slider = Slider(
                title=f"y threshold ({self.config.y_column})",
                start=bounds["y_min"],
                end=bounds["y_max"],
                step=(bounds["y_max"] - bounds["y_min"]) / 100.0 if bounds["y_max"] > bounds["y_min"] else 1.0,
                value=y_thr,
                width=260,
            )
            x_input = TextInput(title="", value=str(x_thr), width=90)
            y_input = TextInput(title="", value=str(y_thr), width=90)

            callback = CustomJS(
                args=dict(
                    source_all=source_all,
                    x_slider=x_slider,
                    y_slider=y_slider,
                    x_input=x_input,
                    y_input=y_input,
                    confusion_div=confusion_div,
                    x_field=self.config.x_column,
                    y_field=self.config.y_column,
                    x_positive_direction=self.config.x_positive_direction,
                    y_positive_direction=self.config.y_positive_direction,
                    x_span=x_span,
                    y_span=y_span,
                ),
                code="""
                    function clamp(val, min, max) {
                        if (val < min) return min;
                        if (val > max) return max;
                        return val;
                    }

                    if (cb_obj === x_input) {
                        var v = parseFloat(x_input.value);
                        if (!isNaN(v)) {
                            v = clamp(v, x_slider.start, x_slider.end);
                            x_slider.value = v;
                        }
                    } else if (cb_obj === y_input) {
                        var v2 = parseFloat(y_input.value);
                        if (!isNaN(v2)) {
                            v2 = clamp(v2, y_slider.start, y_slider.end);
                            y_slider.value = v2;
                        }
                    } else if (cb_obj === x_slider) {
                        x_input.value = String(x_slider.value);
                    } else if (cb_obj === y_slider) {
                        y_input.value = String(y_slider.value);
                    }

                    if (cb_obj === x_input) x_input.value = String(x_slider.value);
                    if (cb_obj === y_input) y_input.value = String(y_slider.value);

                    var x_thr = x_slider.value;
                    var y_thr = y_slider.value;

                    x_span.location = x_thr;
                    y_span.location = y_thr;

                    var data = source_all.data;
                    var x = data[x_field];
                    var y = data[y_field];

                    function is_positive(direction, value, thr) {
                        if (direction === "low") {
                            return value <= thr;
                        }
                        return value >= thr;
                    }

                    function positive_label(direction, field, thr) {
                        var op = direction === "low" ? "&lt;=" : "&gt;=";
                        return field + " " + op + " " + thr.toFixed(3);
                    }

                    function negative_label(direction, field, thr) {
                        var op = direction === "low" ? "&gt;" : "&lt;";
                        return field + " " + op + " " + thr.toFixed(3);
                    }

                    var tp = 0, fp = 0, fn = 0, tn = 0;
                    for (var i = 0; i < x.length; i++) {
                        var xi = x[i];
                        var yi = y[i];
                        if (xi === null || yi === null || !isFinite(xi) || !isFinite(yi)) {
                            continue;
                        }
                        var pred_pos = is_positive(x_positive_direction, xi, x_thr);
                        var actual_pos = is_positive(y_positive_direction, yi, y_thr);
                        if (pred_pos && actual_pos) { tp += 1; }
                        else if (pred_pos && !actual_pos) { fp += 1; }
                        else if (!pred_pos && actual_pos) { fn += 1; }
                        else { tn += 1; }
                    }

                    var total = tp + fp + fn + tn;
                    var acc  = total > 0 ? (tp + tn) / total : NaN;
                    var prec = (tp + fp) > 0 ? tp / (tp + fp) : NaN;
                    var rec  = (tp + fn) > 0 ? tp / (tp + fn) : NaN;
                    var f1   = (prec + rec) > 0 ? 2 * prec * rec / (prec + rec) : NaN;

                    function fmt(v) {
                        if (!isFinite(v)) { return "n/a"; }
                        return (v * 100).toFixed(1) + "%";
                    }

                    var text = ""
                        + "<h3>Confusion matrix</h3>"
                        + "<p><b>Thresholds:</b> Pred + = " + positive_label(x_positive_direction, x_field, x_thr)
                        + ", Actual + = " + positive_label(y_positive_direction, y_field, y_thr) + "</p>"
                        + "<table border='1' cellpadding='3' cellspacing='0'>"
                        + "  <tr>"
                        + "    <th></th>"
                        + "    <th>Actual + (" + positive_label(y_positive_direction, y_field, y_thr) + ")</th>"
                        + "    <th>Actual − (" + negative_label(y_positive_direction, y_field, y_thr) + ")</th>"
                        + "  </tr>"
                        + "  <tr>"
                        + "    <th>Pred + (" + positive_label(x_positive_direction, x_field, x_thr) + ")</th>"
                        + "    <td>TP: " + tp + "</td>"
                        + "    <td>FP: " + fp + "</td>"
                        + "  </tr>"
                        + "  <tr>"
                        + "    <th>Pred − (" + negative_label(x_positive_direction, x_field, x_thr) + ")</th>"
                        + "    <td>FN: " + fn + "</td>"
                        + "    <td>TN: " + tn + "</td>"
                        + "  </tr>"
                        + "</table>"
                        + "<p>"
                        + "  Accuracy: " + fmt(acc) + "<br>"
                        + "  Precision: " + fmt(prec) + "<br>"
                        + "  Recall: " + fmt(rec) + "<br>"
                        + "  F1 score: " + fmt(f1)
                        + "</p>";
                    confusion_div.text = text;
                """,
            )

            for widget in (x_slider, y_slider, x_input, y_input):
                widget.js_on_change("value", callback)

            controls.append(row(x_slider, x_input))
            controls.append(row(y_slider, y_input))
            controls.append(confusion_div)

        metrics_div = Div(text=metrics_html, width=350)

        right_panel_children = [metrics_div]
        if controls:
            right_panel_children.extend(controls)
        right_panel = column(*right_panel_children)
        layout = row(p, right_panel)

        plot_path = results_dir / self.config.output_filename
        save(layout, filename=str(plot_path), title=self.config.title or "Interactive scatter plot")
        return plot_path

    def run(self, job: Job) -> Result:
        """Execute the plotting workflow synchronously."""
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        self._configure_logging(run_dir)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(
            job.id,
            JobStatus.RUNNING,
            started_at=started_at,
            registry_path=self.config.registry_path,
        )

        result_obj: Result | None = None
        error: Exception | None = None

        try:
            df_raw = self._load_dataframe()
            rows_loaded = len(df_raw)
            cleaned_df, drops = self._select_and_clean_data(df_raw)
            metrics_calc, metrics_html = self._compute_metrics(cleaned_df)
            plot_path = self._build_interactive_layout(cleaned_df, results_dir, metrics_html)

            filtered_csv_path: Path | None = None
            if self.config.export_filtered_data:
                filtered_csv_path = results_dir / "filtered_data.csv"
                cleaned_df.to_csv(filtered_csv_path, index=False)

            metrics: dict[str, float | int | str] = {
                "rows_loaded": rows_loaded,
                "x_scale": self.config.x_scale,
                "y_scale": self.config.y_scale,
            }
            metrics.update({k: int(v) for k, v in drops.items()})
            metrics.update(metrics_calc)
            paths: dict[str, Path] = {"plot_html": plot_path}
            if filtered_csv_path:
                paths["filtered_data_csv"] = filtered_csv_path
                series = results_dir / "scatter_series.csv"
                scatter_series(series, cleaned_df, self.config.x_column, self.config.y_column, self.config.color_column)
                paths["scatter_series_csv"] = series

            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.COMPLETED,
                metrics=scalar_metrics(metrics),
                paths=paths,
                extra={
                    "columns": {
                        "x": self.config.x_column,
                        "y": self.config.y_column,
                        "color": self.config.color_column,
                        "smiles": self.config.smiles_column,
                    },
                    "scales": {"x": self.config.x_scale, "y": self.config.y_scale},
                    "thresholds_enabled": self.config.thresholds_enabled,
                },
            )
        except Exception as exc:  # pragma: no cover - defensive guard
            error = exc
            logger.exception("Scatter plot workflow failed: %s", exc)
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.FAILED,
                metrics={},
                paths={},
                extra={"error": str(exc)},
            )

        finished_at = datetime.now().astimezone()
        job.finished_at = finished_at
        job.status = result_obj.status if result_obj else JobStatus.FAILED
        job.metadata.update(
            {
                "rows_loaded": result_obj.metrics.get("rows_loaded") if result_obj else None,
                "rows_plotted": result_obj.metrics.get("rows_plotted") if result_obj else None,
            }
        )
        job.save_metadata(run_dir / "metadata.json")
        update_status(
            job.id,
            job.status,
            finished_at=finished_at,
            registry_path=self.config.registry_path,
        )

        if result_obj is not None:
            result_obj.save(results_dir / "result_record.json")

        if error:
            raise error

        return result_obj
