import sys

import pytest

from scripts import run_local_matrix


def test_skip_install_flag_warns_and_keeps_default_behavior(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['run_local_matrix.py', '--skip-install'])
    monkeypatch.setattr(run_local_matrix, 'run_matrix', lambda **_: [])
    monkeypatch.setattr(run_local_matrix, 'print_summary', lambda _: None)

    with pytest.warns(FutureWarning, match='--skip-install is deprecated'):
        assert run_local_matrix.main() == 0
