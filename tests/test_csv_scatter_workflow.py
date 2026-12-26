import json
from pathlib import Path

import pytest

from cadd_datascience import CsvScatterConfig, CsvScatterWorkflow
from caddforge.core.job import JobStatus


def _write_csv(path: Path) -> None:
    path.write_text(
        "x,y,color\n"
        "1,10,0.1\n"
        "10,100,0.5\n"
        "0,-5,1.0\n",
        encoding="utf-8",
    )


def test_config_requires_existing_csv(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"
    with pytest.raises(ValueError):
        CsvScatterConfig(csv_path=missing, x_column="x", y_column="y")


def test_workflow_creates_plot_and_results(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    _write_csv(csv_path)
    run_dir = tmp_path / "run_dir"
    registry_path = tmp_path / "registry.sqlite"

    config = CsvScatterConfig(
        csv_path=csv_path,
        x_column="x",
        y_column="y",
        color_column="color",
        x_scale="log",  # forces dropping the zero entry
        y_scale="linear",
        x_positive_direction="high",
        y_positive_direction="low",
        run_directory=run_dir,
        registry_path=registry_path,
    )
    workflow = CsvScatterWorkflow(config)
    job = workflow.prepare_job()
    result = workflow.run(job)

    assert result.status == JobStatus.COMPLETED
    plot_path = result.paths["plot_html"]
    assert plot_path.exists()

    filtered_csv = run_dir / "results" / "filtered_data.csv"
    assert filtered_csv.exists()
    summary = json.loads((run_dir / "results" / "result_record.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["rows_loaded"] == 3
    assert summary["metrics"]["rows_plotted"] == 2
    # identity metrics are reported for both reference axes
    assert "r2_identity" in summary["metrics"]
    assert "r2_identity_yref" in summary["metrics"]
    mixed = workflow._load_dataframe()
    mixed.loc[2, "y"] = 5
    metrics, _ = workflow._compute_metrics(mixed)
    assert metrics["rmse_identity_log10"] == pytest.approx(1.0)


def test_disabled_table_export(tmp_path: Path) -> None:
    path = tmp_path / "input.csv"
    _write_csv(path)
    workflow = CsvScatterWorkflow(CsvScatterConfig(
        csv_path=path, x_column="x", y_column="y", export_filtered_data=False,
        run_directory=tmp_path / "run", registry_path=tmp_path / "registry.sqlite",
    ))
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.COMPLETED
    assert set(result.paths) == {"plot_html"}
    assert not list((tmp_path / "run" / "results").glob("*.csv"))


@pytest.mark.parametrize("x,y", [("x","x"), ("zero","x"), ("x","y")])
def test_axis_selection(tmp_path: Path, x:str, y:str) -> None:
    path = tmp_path / "input.csv"
    path.write_text("zero,x,y\n0,1,4000000001\n0,2,4000000002\n0,3,4000000003\n")
    workflow = CsvScatterWorkflow(CsvScatterConfig(
        csv_path=path, x_column=x, y_column=y,
        run_directory=tmp_path/"run", registry_path=tmp_path/"registry.sqlite",
    ))
    result = workflow.run(workflow.prepare_job())
    assert result.status==JobStatus.COMPLETED
    if x=="zero":
        assert "ols_slope" not in result.metrics
        assert "r2_identity" not in result.metrics
        assert result.metrics["rmse_identity"]==pytest.approx((14/3)**0.5)
        assert result.metrics["r2_identity_yref"]==pytest.approx(-6)
        assert workflow._compute_thresholds(workflow._load_dataframe())[2]["x_max"]>0
    elif x==y:
        assert result.metrics["r2_identity"]==1
    else:
        assert result.metrics["r2_identity"]==pytest.approx(1-3*4000000000**2/2)
    with pytest.raises(ValueError,match="reserved"):
        CsvScatterConfig(csv_path=path,x_column=x,y_column=y,output_filename="scatter_series.csv")
