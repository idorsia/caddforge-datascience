"""Workflow for distribution diagnostics and normality checks on CSV columns."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from caddforge.config import BaseConfig
from caddforge.core.execution import default_run_directory
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow

from ..tables import finite_values, scalar_metrics, write_diagnostics, write_series

logger = logging.getLogger(__name__)


class DistributionDiagnosticsConfig(BaseConfig):  # type: ignore[misc]
    """Configuration for distribution diagnostics on one numeric column.

    The tool computes basic summary stats, runs a few normality tests, and writes a
    histogram + Q–Q plot for both the raw values and (optionally) the log of positive
    values.
    """

    csv_path: Path = Field(description="Path to CSV file.")
    column: str = Field(default="value", description="Column to analyze.")
    bins: int = Field(default=50, ge=5, description="Histogram bins.")
    clip_std: float | None = Field(
        default=None,
        description="Optional: clip to +/- this many standard deviations from mean for plotting only.",
    )
    sample_size: int = Field(
        default=5000,
        ge=100,
        description="Maximum sample size for Shapiro and Q–Q plotting (for very large datasets).",
    )
    random_seed: int = Field(default=0, description="Seed for downsampling.")
    include_log: bool = Field(
        default=True,
        description="Also analyze log of positive values (requires at least 3 positive values).",
    )
    plot_filename: str = Field(default="distribution_diagnostics.png", description="Saved plot filename under results/.")
    results_filename: str = Field(default="results.json", description="Saved JSON report under results/.")

    @model_validator(mode="after")
    def _distinct_outputs(self) -> DistributionDiagnosticsConfig:
        reserved = {"histogram.csv", "quantiles.csv", "diagnostics.csv"}
        plot = Path(self.plot_filename).name
        report = self.report_name.name
        if plot in reserved | {report, "results.json", "result_record.json"} or report in reserved:
            raise ValueError("Output filenames conflict with reserved results")
        return self

    @property
    def report_name(self) -> Path:
        """Keep the scientific report separate from canonical job records."""
        name = Path(self.results_filename)
        if name.name in {"results.json", "result_record.json"}:
            return Path("distribution_report.json")
        return name

    @classmethod
    def example(cls) -> dict:  # pragma: no cover
        return {
            "csv_path": "data.csv",
            "column": "value",
            "bins": 50,
            "clip_std": None,
            "sample_size": 5000,
            "random_seed": 0,
            "include_log": True,
            "plot_filename": "distribution_diagnostics.png",
            "results_filename": "results.json",
        }


class DistributionDiagnosticsWorkflow(Workflow):  # type: ignore[misc]
    """Compute distribution diagnostics and save plots + JSON report."""

    tool_name = "distribution-diagnostics"
    section = "datascience"

    def __init__(self, config: DistributionDiagnosticsConfig, **_compat):
        self.config = config

    def prepare_job(self) -> Job:
        """Allocate run directory, persist metadata/config, and register the job."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={"section": self.section},
        )
        job.save_metadata(run_dir / "metadata.json")
        self._write_config(run_dir / "config.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job: Job) -> Result:
        """Execute the analysis and write plot/report into results/."""
        run_dir = job.run_directory or self._default_run_directory(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        log_path = run_dir / "stdout.log"
        run_logger, handler = self._setup_logger(log_path, job.id)

        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        try:
            report_path, plot_path, metrics = self._analyze(results_dir, run_logger)
            status = JobStatus.COMPLETED
            extra = {"column": self.config.column}
            paths = {
                "diagnostics_csv": results_dir / "diagnostics.csv",
                "histogram_csv": results_dir / "histogram.csv",
                "quantiles_csv": results_dir / "quantiles.csv",
                "report_json": report_path,
                "plot_png": plot_path,
                "log": log_path,
            }
        except Exception as exc:  # pragma: no cover
            run_logger.exception("Distribution diagnostics failed")
            status = JobStatus.FAILED
            metrics = {"error": str(exc)}
            extra = {"traceback": repr(exc)}
            paths = {"log": log_path}

        finished_at = datetime.now().astimezone()
        job.finished_at = finished_at
        job.status = status
        job.save_metadata(run_dir / "metadata.json")
        update_status(job.id, status, finished_at=finished_at, registry_path=self.config.registry_path)
        if handler:
            run_logger.removeHandler(handler)

        result_obj = Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=status,
            metrics=metrics,
            paths=paths,
            extra=extra,
        )
        result_obj.save(results_dir / "result_record.json")
        return result_obj

    def _analyze(self, results_dir: Path, run_logger: logging.Logger) -> tuple[Path, Path, dict]:
        cfg = self.config
        x = self.numeric_values(cfg)
        return self._analyze_values(x, results_dir, run_logger)

    @staticmethod
    def numeric_values(cfg: DistributionDiagnosticsConfig) -> np.ndarray:
        """Load the selected numeric observations for validation and analysis."""
        df = pd.read_csv(cfg.csv_path)
        if not isinstance(df.index, pd.RangeIndex):
            raise ValueError("Table rows contain extra fields beyond the header")
        if cfg.column not in df.columns:
            raise ValueError(f"Column '{cfg.column}' not found. Available: {list(df.columns)}")

        series = pd.to_numeric(df[cfg.column], errors="coerce").dropna()
        x = series.to_numpy(dtype=float)
        if x.size == 0:
            raise ValueError("No numeric data found after coercion/dropna.")

        return x

    def _analyze_values(self, x: np.ndarray, results_dir: Path, run_logger: logging.Logger) -> tuple[Path, Path, dict]:
        cfg = self.config
        counts = {
            "n_total": int(x.size),
            "n_pos": int(np.sum(x > 0)),
            "n_zero": int(np.sum(x == 0)),
            "n_neg": int(np.sum(x < 0)),
        }
        raw_desc = self._describe_basic(x)
        raw_tests = self._normality_tests(x, sample_size=cfg.sample_size, seed=cfg.random_seed)

        log_desc = None
        log_tests = None
        logx = None
        if cfg.include_log and counts["n_pos"] >= 3:
            logx = np.log(x[x > 0])
            log_desc = self._describe_basic(logx)
            log_tests = self._normality_tests(logx, sample_size=cfg.sample_size, seed=cfg.random_seed)

        recommendation = self._recommend(raw_desc, raw_tests, log_desc, log_tests)
        report = {
            "column": cfg.column,
            "counts": counts,
            "raw": {"summary": raw_desc, "tests": raw_tests},
            "log_positive": {"summary": log_desc, "tests": log_tests},
            "recommendation": recommendation,
        }

        report_path = results_dir / cfg.report_name
        report = finite_values(report)
        write_diagnostics(results_dir / "diagnostics.csv", report)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

        plot_path = results_dir / cfg.plot_filename
        plotted = self._save_plot(plot_path, x, logx, cfg, run_logger)
        write_series(results_dir, plotted)

        metrics = {
            "n_total": counts["n_total"],
            "n_pos": counts["n_pos"],
            "raw_shapiro_p": raw_tests.get("shapiro_p"),
            "raw_dagostino_p": raw_tests.get("dagostino_p"),
            "recommendation": recommendation,
        }
        return report_path, plot_path, scalar_metrics(metrics)

    def _describe_basic(self, x: np.ndarray) -> dict[str, float | int]:
        """Basic distribution summary statistics."""
        from scipy import stats  # local import to keep module import cheap

        return {
            "n": int(x.size),
            "min": float(np.min(x)),
            "p01": float(np.quantile(x, 0.01)),
            "p05": float(np.quantile(x, 0.05)),
            "median": float(np.median(x)),
            "mean": float(np.mean(x)),
            "p95": float(np.quantile(x, 0.95)),
            "p99": float(np.quantile(x, 0.99)),
            "max": float(np.max(x)),
            "std": float(np.std(x, ddof=1)) if x.size > 1 else float("nan"),
            "skew": float(stats.skew(x, bias=False)) if x.size > 2 else float("nan"),
            "kurtosis_excess": float(stats.kurtosis(x, bias=False)) if x.size > 3 else float("nan"),
        }

    def _normality_tests(self, x: np.ndarray, sample_size: int, seed: int) -> dict[str, float | str | bool | None]:
        """Run normality tests on x and return p-values / qualitative results."""
        from scipy import stats  # local import to keep module import cheap

        out: dict[str, float | str | bool | None] = {}
        n = int(x.size)
        rng = np.random.default_rng(seed)

        if n >= 3 and np.all(x == x[0]):
            return {
                "shapiro_p": float("nan"), "shapiro_note": "constant",
                "dagostino_p": float("nan"), "anderson_stat": float("nan"),
                "anderson_5pct_crit": None, "anderson_pass_5pct": None,
            }
        if n >= 3:
            x_sw = x if n <= sample_size else rng.choice(x, sample_size, replace=False)
            out["shapiro_p"] = float(stats.shapiro(x_sw).pvalue)
            out["shapiro_note"] = "sampled" if n > sample_size else "full"
        else:
            out["shapiro_p"] = float("nan")
            out["shapiro_note"] = "n<3"

        if n >= 8:
            out["dagostino_p"] = float(stats.normaltest(x).pvalue)
        else:
            out["dagostino_p"] = float("nan")

        if n >= 5:
            res = stats.anderson(x, dist="norm")
            out["anderson_stat"] = float(res.statistic)
            try:
                idx_5 = list(res.significance_level).index(5.0)
                out["anderson_5pct_crit"] = float(res.critical_values[idx_5])
                out["anderson_pass_5pct"] = bool(res.statistic < res.critical_values[idx_5])
            except ValueError:
                out["anderson_5pct_crit"] = None
                out["anderson_pass_5pct"] = None
        else:
            out["anderson_stat"] = float("nan")
            out["anderson_5pct_crit"] = None
            out["anderson_pass_5pct"] = None
        return out

    def _recommend(
        self,
        raw_desc: dict,
        raw_tests: dict,
        log_desc: dict | None,
        log_tests: dict | None,
    ) -> str:
        """Heuristic recommendation: whether log transform improves normality."""

        def score(t: dict | None) -> float:
            if not t:
                return float("nan")
            pvals = [t.get("shapiro_p", float("nan")), t.get("dagostino_p", float("nan"))]
            pvals = [p for p in pvals if p == p]
            return float(np.mean(pvals)) if pvals else float("nan")

        raw_score = score(raw_tests)
        log_score = score(log_tests)
        if not np.isfinite(raw_score):
            return "Insufficient variation or observations to assess normality"
        if log_desc and log_tests:
            try:
                if (log_score > raw_score * 1.5) and (float(log_desc.get("skew", 0.0)) ** 2 < float(raw_desc.get("skew", 0.0)) ** 2):
                    return "log transform likely improves normality (log-normal-ish)"
                if log_score > raw_score:
                    return "log transform may improve normality"
            except Exception:
                pass
        return "raw scale looks as good or better than log"

    def _save_plot(
        self,
        plot_path: Path,
        x: np.ndarray,
        logx: np.ndarray | None,
        cfg: DistributionDiagnosticsConfig,
        run_logger: logging.Logger,
    ) -> list[tuple[str, tuple, tuple]]:
        """Save histogram + Q–Q plots to disk."""
        import matplotlib

        matplotlib.use("Agg")  # headless
        import matplotlib.pyplot as plt
        from scipy import stats

        rng = np.random.default_rng(cfg.random_seed)

        x_plot = x.copy()
        if cfg.clip_std is not None and x_plot.size > 10:
            mu = float(np.mean(x_plot))
            sd = float(np.std(x_plot, ddof=1))
            lo, hi = mu - cfg.clip_std * sd, mu + cfg.clip_std * sd
            x_plot = x_plot[(x_plot >= lo) & (x_plot <= hi)]
            run_logger.info("Plot clipping applied: kept %s/%s points.", len(x_plot), len(x))

        can_log = logx is not None and logx.size >= 3
        nrows = 2 if can_log else 1
        fig, axes = plt.subplots(nrows=nrows, ncols=2, figsize=(12, 5 * nrows))
        if nrows == 1:
            axes = np.array([axes])

        raw_hist = axes[0, 0].hist(x_plot, bins=cfg.bins)
        axes[0, 0].set_title("Histogram (raw)")
        axes[0, 0].set_xlabel(cfg.column)
        axes[0, 0].set_ylabel("count")

        qq_raw = x if x.size <= cfg.sample_size else rng.choice(x, cfg.sample_size, replace=False)
        raw_pairs, _ = stats.probplot(qq_raw, dist="norm", plot=axes[0, 1])
        plotted = [("raw", raw_hist, raw_pairs)]
        axes[0, 1].set_title("Q–Q vs Normal (raw)")

        if can_log:
            log_plot = np.log(x_plot[x_plot > 0]) if x_plot.size else logx
            log_hist = axes[1, 0].hist(log_plot, bins=cfg.bins)
            axes[1, 0].set_title("Histogram (log of positive values)")
            axes[1, 0].set_xlabel(f"log({cfg.column})")
            axes[1, 0].set_ylabel("count")

            qq_log = logx if logx.size <= cfg.sample_size else rng.choice(logx, cfg.sample_size, replace=False)
            log_pairs, _ = stats.probplot(qq_log, dist="norm", plot=axes[1, 1])
            plotted.append(("ln_positive", log_hist, log_pairs))
            axes[1, 1].set_title("Q–Q vs Normal (log of positive values)")

        fig.suptitle(f"Distribution diagnostics for '{cfg.column}'", fontsize=14)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        return plotted

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        return default_run_directory("runs", job_id)

    def _write_config(self, path: Path) -> None:
        data = self.config.model_dump()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def _setup_logger(self, log_path: Path, job_id: str) -> tuple[logging.Logger, logging.Handler | None]:
        logger_name = f"{__name__}.{job_id}"
        run_logger = logging.getLogger(logger_name)
        run_logger.setLevel(logging.INFO)
        run_logger.propagate = False

        for handler in list(run_logger.handlers):
            run_logger.removeHandler(handler)

        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler | None = None
        try:
            handler = logging.FileHandler(log_path, encoding="utf-8")
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            run_logger.addHandler(handler)
        except OSError:
            handler = None
        return run_logger, handler
