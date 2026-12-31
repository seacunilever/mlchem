import sys

import pytest

from scripts import run_local_matrix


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
