from __future__ import annotations

import pytest


@pytest.fixture
def tmp_dir(tmp_path) -> str:
    """Compatibility fixture for legacy script-style tests expecting a string path."""
    return str(tmp_path)


def pytest_terminal_summary(terminalreporter) -> None:
    """End a run of the oracle tier with the formats its folder has no file for (see test_oracle_openmpt.py)."""
    reports = (report for key in ("passed", "failed", "skipped", "xfailed") for report in
               terminalreporter.stats.get(key, ()))
    if any("test_oracle_openmpt.py" in getattr(report, "nodeid", "") for report in reports):
        from .test_oracle_openmpt import FILES, ORACLE_DIR, missing_formats
        if ORACLE_DIR:
            terminalreporter.write_line(f"oracle folder: {missing_formats(FILES)}")
