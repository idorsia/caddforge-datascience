"""Table-only batch declarations for compatible Core environments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from caddforge.config import BaseConfig
from caddforge.core import InputPort, OutputPort
from caddforge.host import (
    Capabilities,
    Cardinality,
    Column,
    HostSpec,
    InputSemantics,
    Item,
    OutputSemantics,
    Requirement,
    Requirements,
)

from .csv_scatter.workflow import CsvScatterConfig, CsvScatterWorkflow
from .distribution_diagnostics.workflow import (
    DistributionDiagnosticsConfig,
    DistributionDiagnosticsWorkflow,
)
from .tables import DIAGNOSTICS, HISTOGRAM, QUANTILES, SCATTER


def _output(
    key: str,
    role: str,
    fmt: str,
    columns: tuple[str, ...] = (),
    *,
    required: bool = True,
) -> OutputPort:
    return OutputPort(
        key,
        "file",
        key,
        required=required,
        semantics=OutputSemantics(
            role,
            fmt,
            "table" if columns else "artifact",
            columns=tuple(Column(name, name) for name in columns),
            records_per_item=Cardinality(0, None) if columns else Cardinality(),
        ),
    )


def _spec(model: type[BaseConfig], packages: tuple[str, ...]) -> HostSpec:
    excluded = {
        "csv_path",
        "output_filename",
        "results_filename",
        "plot_filename",
        *BaseConfig.model_fields,
    }
    requirements = tuple(
        Requirement(
            name=name,
            kind="package",
            remedy="Install caddforge-datascience with its dependencies",
        )
        for name in packages
    )
    return HostSpec(
        editable=tuple(f for f in model.model_fields if f not in excluded),
        requirements=Requirements(planning=requirements, local=requirements),
        setup=Capabilities(),
        execution=Capabilities(),
        results=Capabilities(),
    )


class ScatterHost:
    """Scatter accepts a single table, with optional molecule annotations."""

    host_spec = _spec(CsvScatterConfig, ("pandas", "bokeh"))
    host_input_ports = (
        InputPort(
            "table",
            "tabular_scores",
            "csv_path",
            semantics=InputSemantics(
                "observations",
                ("csv", "tsv"),
                constraints=(
                    "Numeric x_column and y_column with at least one finite pair after axis filtering",
                    "Optional color_column numeric",
                    "Selected hover_columns, smiles_column and id_column must exist",
                ),
            ),
        ),
    )
    output_ports = (
        _output("plot_html", "interactive scatter", "html"),
        _output("filtered_data_csv", "filtered observations", "csv", required=False),
        _output(
            "scatter_series_csv",
            "scatter series in original units",
            "csv",
            SCATTER,
            required=False,
        ),
    )

    @staticmethod
    def inspect_host_input(
        name: str, path: Path, index: int, settings: dict[str, Any]
    ) -> Item:
        """Use the workflow parser and cleaning policy on the retained asset."""
        try:
            cfg = CsvScatterConfig(csv_path=path, **settings)
            workflow = CsvScatterWorkflow(cfg)
            frame, _ = workflow._select_and_clean_data(workflow._load_dataframe())
        except (LookupError, TypeError) as exc:
            raise ValueError("Invalid table or column") from exc
        xy = frame[[cfg.x_column, cfg.y_column]].to_numpy(dtype=float)
        if not np.isfinite(xy).all(axis=1).any() or np.isinf(xy).any():
            raise ValueError("No usable axes")
        if cfg.color_column and not np.isfinite(frame[cfg.color_column]).any():
            raise ValueError("No numeric color")
        return Item(
            format="tsv"
            if cfg.csv_sep == "\t" or (cfg.csv_sep is None and path.suffix == ".tsv")
            else "csv",
            records=("table",),
        )


class DiagnosticsHost:
    """Distribution analysis of one numeric column."""

    host_spec = _spec(DistributionDiagnosticsConfig, ("pandas", "scipy", "matplotlib"))
    host_input_ports = (
        InputPort(
            "table",
            "tabular_scores",
            "csv_path",
            semantics=InputSemantics(
                "observations",
                ("csv",),
                constraints=("column must contain finite numeric observations",),
            ),
        ),
    )
    output_ports = (
        _output("plot_png", "histogram and normal probability plot", "png"),
        _output("report_json", "distribution report", "json"),
        _output("diagnostics_csv", "summary and normality tests", "csv", DIAGNOSTICS),
        _output("histogram_csv", "histogram bins", "csv", HISTOGRAM),
        _output("quantiles_csv", "normal probability series", "csv", QUANTILES),
    )

    @staticmethod
    def inspect_host_input(
        name: str, path: Path, index: int, settings: dict[str, Any]
    ) -> Item:
        """Use the same numeric selection as the calculation."""
        values = DistributionDiagnosticsWorkflow.numeric_values(
            DistributionDiagnosticsConfig(csv_path=path, **settings)
        )
        if not np.isfinite(values).all():
            raise ValueError("Invalid numeric column")
        return Item(format="csv", records=("table",))
