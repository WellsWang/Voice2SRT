from __future__ import annotations

import pytest


@pytest.fixture
def user_env(tmp_path):
    """Isolated APPDATA/LOCALAPPDATA/USERPROFILE values for config tests."""
    return {
        "APPDATA": str(tmp_path / "roaming"),
        "LOCALAPPDATA": str(tmp_path / "local"),
        "USERPROFILE": str(tmp_path / "home"),
    }
