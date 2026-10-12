from pathlib import Path

import pandas as pd

from cadd_datascience.distribution_diagnostics.workflow import (
    DistributionDiagnosticsConfig,
    DistributionDiagnosticsWorkflow,
)
from caddforge.core.job import JobStatus


def test_distribution_diagnostics_writes_outputs(tmp_path: Path) -> None:
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]})
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    cfg = DistributionDiagnosticsConfig(
        csv_path=csv_path,
        column="value",
        include_log=True,
        run_directory=tmp_path / "run",
    )
    wf = DistributionDiagnosticsWorkflow(cfg)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert Path(result.paths["report_json"]).exists()
    assert Path(result.paths["plot_png"]).exists()
