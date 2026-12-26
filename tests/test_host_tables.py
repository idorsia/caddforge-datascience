"""Installed-wheel, protocol-only examples with independent scientific expectations."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("caddforge.host", reason="Published legacy Core without Host API")
from caddforge.host.conformance import Client, check_descriptor, check_review


def _upload(client: Client, text: str) -> dict[str, list[str]]:
    data = text.encode()
    asset = client.call(
        "upload",
        data=base64.b64encode(data).decode(),
        suffix=".csv",
        sha256=hashlib.sha256(data).hexdigest(),
    )
    return {"table": [asset["handle"]]}


def _artifacts(client: Client, review: dict[str, Any]) -> dict[str, bytes]:
    job = client.call(
        "submit",
        key="example",
        review=review["review"],
        fingerprint=review["fingerprint"],
    )["job"]
    for _ in range(30):
        status = client.call("status", job=job)["status"]
        if status not in ("PENDING", "RUNNING"):
            break
        time.sleep(0.2)
    assert status == "COMPLETED", client.call("logs", job=job)
    page = client.call("results", job=job)
    assert page["snapshot"] == review["snapshot"]
    artifacts = {}
    for row in page["rows"]:
        if row["kind"] == "artifact":
            asset = row["asset"]
            data = base64.b64decode(
                client.call("download", handle=asset["handle"])["data"]
            )
            assert hashlib.sha256(data).hexdigest() == asset["sha256"]
            artifacts[row["name"]] = data
    assert set(artifacts) == {
        p["result_path_key"] for p in page["snapshot"]["descriptor"]["outputs"]
    }
    return artifacts


def _rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode())))


@pytest.mark.parametrize("scatter", [True, False])
def test_file_only_batch(tmp_path: Path, scatter: bool) -> None:
    client = Client(
        sys.executable, {**os.environ, "CADDFORGE_HOST_ROOT": str(tmp_path / "state")}
    )
    name = "csv-scatter" if scatter else "distribution-diagnostics"
    tool = check_descriptor(client, "datascience/" + name)
    assert [p["name"] for p in tool["inputs"]] == ["table"]
    assert tool["inputs"][0]["semantics"]["constraints"]
    settings = (
        {
            "x_column": "value",
            "y_column": "y",
            "x_scale": "log",
            "color_column": "c",
            "hover_columns": ["value"],
        }
        if scatter
        else {"bins": 5}
    )
    for csv_text in [
        "value,y,c\n11,1,2,3\n12,2,4,5\n",
        "value,y,c\n0,1,2,3\n1,2,4,5\n",
        "changed,y,c\n1,2,3\n",
        "value,y,c\ninvalid,2,3\n",
    ]:
        invalid = client.request(
            "validate",
            tool=tool["id"],
            descriptor=tool["descriptor_fingerprint"],
            settings=settings,
            inputs=_upload(client, csv_text),
        )
        assert invalid["fields"][0]["loc"] == ["inputs", "table", 0]
    data = "value,y,c\n1,2,3\n0,1,3\n2,4,\n3,6,5\n4,8,2\n5,10,7\n"
    review = check_review(client, tool, _upload(client, data), settings)
    artifacts = _artifacts(client, review)
    if scatter:
        assert b"Bokeh" in artifacts["plot_html"]
        rows = _rows(artifacts["scatter_series_csv"])
        assert [int(r["source_row"]) for r in rows] == [1, 3, 4, 5, 6]
        assert [float(r["x"]) for r in rows] == [1, 2, 3, 4, 5]
        assert [float(r["y"]) for r in rows] == [2, 4, 6, 8, 10]
        assert rows[1]["color"] == ""
        assert len(_rows(artifacts["filtered_data_csv"])) == 5
    else:
        assert artifacts["plot_png"].startswith(b"\x89PNG")
        report = json.loads(artifacts["report_json"])
        assert report["raw"]["tests"]["dagostino_p"] is None
        assert report["raw"]["summary"]["mean"] == 2.5
        rows = _rows(artifacts["diagnostics_csv"])
        assert any(r["statistic"] == "dagostino_p" and not r["value"] for r in rows)
        for scale, expected in [
            ("raw", np.arange(6)),
            ("ln_positive", np.log(np.arange(1, 6))),
        ]:
            pairs = [
                r for r in _rows(artifacts["quantiles_csv"]) if r["scale"] == scale
            ]
            np.testing.assert_allclose([float(r["observed"]) for r in pairs], expected)
            bins = [r for r in _rows(artifacts["histogram_csv"]) if r["scale"] == scale]
            assert [int(r["count"]) for r in bins] == np.histogram(expected, bins=5)[
                0
            ].tolist()


def test_same_axis_single_column(tmp_path: Path) -> None:
    client = Client(
        sys.executable, {**os.environ, "CADDFORGE_HOST_ROOT": str(tmp_path / "state")}
    )
    tool = check_descriptor(client, "datascience/csv-scatter")
    review = check_review(
        client,
        tool,
        _upload(client, "value\n1\n2\n3\n"),
        {"x_column": "value", "y_column": "value"},
    )
    points = _rows(_artifacts(client, review)["scatter_series_csv"])
    assert [(row["x"], row["y"]) for row in points] == [
        ("1", "1"),
        ("2", "2"),
        ("3", "3"),
    ]
