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
        registry_path=tmp_path / "registry.sqlite",
        run_directory=tmp_path / "run",
    )
    wf = DistributionDiagnosticsWorkflow(cfg)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert Path(result.paths["report_json"]).exists()
    assert Path(result.paths["plot_png"]).exists()


def test_plotted_subsets(tmp_path: Path) -> None:
    import numpy as np
    from scipy import stats

    values = np.arange(-10, 111, dtype=float)
    path = tmp_path / "table.csv"
    pd.DataFrame({"value": values}).to_csv(path, index=False)
    config = DistributionDiagnosticsConfig(
        csv_path=path,
        bins=8,
        clip_std=1,
        sample_size=100,
        random_seed=17,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = DistributionDiagnosticsWorkflow(config)
    result = workflow.run(workflow.prepare_job())
    hist = pd.read_csv(result.paths["histogram_csv"])
    qq = pd.read_csv(result.paths["quantiles_csv"])
    rng = np.random.default_rng(17)
    clipped = values[np.abs(values - values.mean()) <= values.std(ddof=1)]
    for scale, full, plotted in (
        ("raw", values, clipped),
        ("ln_positive", np.log(values[values > 0]), np.log(clipped[clipped > 0])),
    ):
        expected = rng.choice(full, 100, replace=False)
        theoretical, observed = stats.probplot(expected, fit=False)
        pairs = qq[qq.scale == scale]
        np.testing.assert_allclose(pairs.theoretical, theoretical, atol=1e-12)
        np.testing.assert_allclose(pairs.observed, observed, atol=1e-12)
        counts, edges = np.histogram(plotted, bins=8)
        bins = hist[hist.scale == scale]
        np.testing.assert_array_equal(bins["count"], counts)
        np.testing.assert_allclose(bins.left, edges[:-1])
        np.testing.assert_allclose(bins.right, edges[1:])


def test_unavailable_constant_statistics(tmp_path: Path) -> None:
    import json
    import pytest

    path = tmp_path / "input.csv"
    path.write_text("value\n" + "2\n" * 10)
    with pytest.raises(ValueError, match="reserved"):
        DistributionDiagnosticsConfig(csv_path=path, results_filename="histogram.csv")
    workflow = DistributionDiagnosticsWorkflow(
        DistributionDiagnosticsConfig(
            csv_path=path,
            run_directory=tmp_path / "run",
            registry_path=tmp_path / "registry.sqlite",
        )
    )
    result = workflow.run(workflow.prepare_job())
    report = json.loads(result.paths["report_json"].read_text())
    for scale in ("raw", "log_positive"):
        tests = report[scale]["tests"]
        assert tests["anderson_pass_5pct"] is None
        assert tests["shapiro_p"] is None and tests["shapiro_note"] == "constant"
