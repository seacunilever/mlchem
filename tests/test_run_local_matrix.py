import importlib.util
from pathlib import Path
import sys

import pytest


_RUN_LOCAL_MATRIX_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "run_local_matrix.py"
)
_RUN_LOCAL_MATRIX_SPEC = importlib.util.spec_from_file_location(
    "run_local_matrix_under_test",
    _RUN_LOCAL_MATRIX_PATH,
)
assert _RUN_LOCAL_MATRIX_SPEC is not None
assert _RUN_LOCAL_MATRIX_SPEC.loader is not None
run_local_matrix = importlib.util.module_from_spec(_RUN_LOCAL_MATRIX_SPEC)
sys.modules[_RUN_LOCAL_MATRIX_SPEC.name] = run_local_matrix
_RUN_LOCAL_MATRIX_SPEC.loader.exec_module(run_local_matrix)


def test_skip_install_flag_warns_and_keeps_default_behavior(monkeypatch):
    observed = {}

    def run_matrix(**kwargs):
        observed.update(kwargs)
        return []

    monkeypatch.setattr(sys, 'argv', ['run_local_matrix.py', '--skip-install'])
    monkeypatch.setattr(run_local_matrix, 'run_matrix', run_matrix)
    monkeypatch.setattr(run_local_matrix, 'print_summary', lambda _: None)

    with pytest.warns(FutureWarning, match='removed in v1.4.0'):
        assert run_local_matrix.main() == 0
    assert observed['skip_install'] is True
