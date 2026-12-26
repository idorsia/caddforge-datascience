"""Plugin entry point wiring data science tools."""

from __future__ import annotations

from importlib.util import find_spec

from caddforge.core import ArtifactKind, InputPort, ToolPlugin

from .csv_scatter.workflow import CsvScatterConfig, CsvScatterWorkflow
from .distribution_diagnostics.workflow import (
    DistributionDiagnosticsConfig,
    DistributionDiagnosticsWorkflow,
)

if find_spec("caddforge.host") is not None:
    from .host import DiagnosticsHost, ScatterHost
else:

    class DiagnosticsHost:
        pass

    class ScatterHost:
        pass


class CsvScatterTool(ScatterHost, ToolPlugin):
    """Plugin entry class for CSV scatter plotting."""

    section = "datascience"
    name = "csv-scatter"
    config_cls = CsvScatterConfig
    workflow_cls = CsvScatterWorkflow
    input_ports = (InputPort("table", ArtifactKind.TABULAR_SCORES, "csv_path"),)


class DistributionDiagnosticsTool(DiagnosticsHost, ToolPlugin):
    """Plugin entry class for distribution diagnostics."""

    section = "datascience"
    name = "distribution-diagnostics"
    config_cls = DistributionDiagnosticsConfig
    workflow_cls = DistributionDiagnosticsWorkflow
    input_ports = (InputPort("table", ArtifactKind.TABULAR_SCORES, "csv_path"),)
