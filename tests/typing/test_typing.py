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
def test_assert_types(checker: str, subcommand: str) -> None:
    """Tests results of the type checkers directly using `assert_type` calls."""
    # Common tests for all type checkers
    directory = Path(__file__).parent
    files = [
        (directory / name).as_posix() for name in ("assert_type_all.py", "pydantic_validate.py")
    ]
    if find_spec("polars") is not None:
        files.append((directory / "pandera_validate.py").as_posix())

    # Checker-specific tests (if they exist)
    checker_file = directory / f"assert_type_{checker}.py"
    if checker_file.exists():
        files.append(checker_file.as_posix())

    for file in files:
        command = [checker]
        if subcommand:
            command.append(subcommand)
        command.append(file)

        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, (
            f"Type checker {checker} failed on {file}:\n{result.stdout}\n{result.stderr}"
        )
