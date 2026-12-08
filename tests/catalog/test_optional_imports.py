import subprocess
import sys
from textwrap import dedent

import pytest


@pytest.mark.parametrize(
    "setup",
    [
        "sys.modules['pydantic'] = None",
        "from pydantic import version; version.version_short = lambda: '2.11'",
        "from pydantic import version; version.version_short = lambda: '3.0'",
    ],
    ids=["missing", "too-old", "unsupported-major"],
)
def test_catalog_dependency_does_not_leak_into_base_package(setup: str) -> None:
    program = (
        "import sys\n"
        + setup
        + "\n"
        + dedent(
            """
        import daglite

        @daglite.task
        def square(x: int) -> int:
            return x * x

        with daglite.session():
            assert daglite.map_tasks(square, [2, 3]) == [4, 9]

        try:
            import daglite.catalog
        except ImportError as error:
            assert "pip install 'daglite[catalog]'" in str(error), str(error)
        else:
            raise AssertionError("Catalog loaded with an unsupported Pydantic installation")
        """
        )
    )
    subprocess.run(
        [sys.executable, "-B", "-c", program], check=True, capture_output=True, text=True
    )
