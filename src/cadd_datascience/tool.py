"""Plugin entry point wiring data science tools."""

from __future__ import annotations

from caddforge.core import ArtifactKind, InputPort, ToolPlugin

from .csv_scatter.workflow import CsvScatterConfig, CsvScatterWorkflow
from .distribution_diagnostics.workflow import DistributionDiagnosticsConfig, DistributionDiagnosticsWorkflow


class CsvScatterTool(ToolPlugin):
    """Plugin entry class for CSV scatter plotting."""

    section = "datascience"
    name = "csv-scatter"
    config_cls = CsvScatterConfig
    workflow_cls = CsvScatterWorkflow
    input_ports = (InputPort("table", ArtifactKind.TABULAR_SCORES, "csv_path"),)


class DistributionDiagnosticsTool(ToolPlugin):
    """Plugin entry class for distribution diagnostics."""

    section = "datascience"
    name = "distribution-diagnostics"
    config_cls = DistributionDiagnosticsConfig
    workflow_cls = DistributionDiagnosticsWorkflow
    input_ports = (InputPort("table", ArtifactKind.TABULAR_SCORES, "csv_path"),)
