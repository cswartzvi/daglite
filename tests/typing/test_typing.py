import subprocess
from importlib.util import find_spec
from pathlib import Path

import pytest


@pytest.mark.slow
@pytest.mark.parametrize(
    "checker,subcommand",
    [
        ("pyright", None),
        ("mypy", None),
        ("pyrefly", "check"),
        ("ty", "check"),
    ],
)
def test_assert_types(checker: str, subcommand: str | None) -> None:
    """Check public typing contracts for both workspace members."""
    shared = Path(__file__).resolve().parent
    workspace = shared.parents[1]
    catalog = workspace / "packages/daglite-catalog/tests/typing"
    files = [shared / "assert_type_all.py", catalog / "catalog_pandas.py"]
    if find_spec("polars") is not None:
        files.append(catalog / "catalog_polars.py")

    checker_file = shared / f"assert_type_{checker}.py"
    if checker_file.exists():
        files.append(checker_file)

    command = [checker]
    if subcommand:
        command.append(subcommand)
    for file in files:
        result = subprocess.run([*command, file], cwd=workspace, capture_output=True, text=True)
        assert result.returncode == 0, (
            f"Type checker {checker} failed on {file}:\n{result.stdout}\n{result.stderr}"
        )
