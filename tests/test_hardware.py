import json
from pathlib import Path

from typer.testing import CliRunner

from tokencheck.cli import app
from tokencheck.system.hardware import _parse_nvidia_csv, inspect_hardware


runner = CliRunner()


def test_nvidia_csv_parser_records_memory_in_bytes() -> None:
    result = _parse_nvidia_csv("Example GPU, 8192, 555.10\n")

    assert result[0].name == "Example GPU"
    assert result[0].memory_bytes == 8192 * 1024 * 1024
    assert result[0].driver_version == "555.10"


def test_hardware_report_is_local_and_capacity_bounded(tmp_path: Path) -> None:
    report = inspect_hardware(tmp_path)

    assert report.network_required is False
    assert report.logical_cpus > 0
    assert report.memory_total_bytes > 0
    assert report.disk_total_bytes >= report.disk_free_bytes
    assert report.inspected_path == str(tmp_path.resolve())


def test_hardware_cli_writes_report(tmp_path: Path) -> None:
    output = tmp_path / "hardware.json"
    result = runner.invoke(
        app,
        ["hardware", "inspect", "--path", str(tmp_path), "--output", str(output)],
    )

    assert result.exit_code == 0, result.output
    stored = json.loads(output.read_text(encoding="utf-8"))
    displayed = json.loads(result.stdout)
    assert stored == displayed
    assert stored["network_required"] is False
