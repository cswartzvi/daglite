import os
import re
import sys
import sysconfig

import pytest


def test_nox_python_build() -> None:
    """Checks that the interpreter matches the version and build in the Nox session name."""
    session = os.environ.get("NOX_CURRENT_SESSION", "")
    if not re.fullmatch(r"test-3\.\d+t?", session):
        pytest.skip("Requires a versioned Nox test session")

    suffix = "t" if sysconfig.get_config_var("Py_GIL_DISABLED") else ""
    assert session == f"test-{sys.version_info.major}.{sys.version_info.minor}{suffix}"
