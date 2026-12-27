# /// script
# dependencies = ["nox", "nox-uv"]
# ///

"""Test, type check and format both Daglite workspace members."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nox
import nox_uv

nox.options.default_venv_backend = "uv"
nox.options.sessions = ["test", "check", "lint"]


# Register opt-in interpreters separately so `nox -s test` skips them.
@nox.session(name="test-3.15t", python="3.15t", default=False)
@nox.session(name="test-3.15", python="3.15", default=False)
@nox.session(name="test-3.14t", python="3.14t", default=False)
@nox.session(python=["3.11", "3.12", "3.13", "3.14"])
def test(session: nox.Session) -> None:
    """Run the test suite with branch coverage (with optional arguments)."""
    if session.venv_backend != "uv":
        session.error("Test sessions require the uv backend.")

    # Nox treats +gil as part of an executable name. Let uv select the build during sync.
    python = session.python
    if python in ("3.14", "3.15"):
        python = f"{python}+gil"

    sync_args: list[str] = []
    pytest_args: list[str] = []
    if python == "3.14t" or os.environ.get("DAGLITE_SKIP_POLARS") == "true":
        sync_args.append("--no-extra=polars")
        # Doctest collection imports these modules even when Polars is absent.
        pytest_args = [
            "--ignore=packages/daglite-catalog/src/daglite/integrations/pandera/polars.py",
            "--ignore=packages/daglite-catalog/tests/integrations/test_pandera_polars.py",
            "--ignore=tests/typing/pandera_validate.py",
        ]

    session.run_install(
        "uv",
        "sync",
        "--active",
        "--locked",
        "--no-default-groups",
        "--group=test",
        "--all-packages",
        "--all-extras",
        f"--python={python}",
        *sync_args,
    )
    session.run(
        "python",
        "-m",
        "pytest",
        "--cov",
        "--cov-branch",
        "--cov-report=term-missing",
        *pytest_args,
        *session.posargs,
    )


@nox.session(python=False, default=False)
def wheels(session: nox.Session) -> None:
    """Test each distribution alone and the catalog extra in fresh environments."""
    with TemporaryDirectory(dir=session.create_tmp()) as tmp:
        output = Path(tmp).resolve()
        session.run("uv", "build", "--wheel", "--all-packages", "--out-dir", output)
        core = next(output.glob("daglite-*.whl"))
        catalog = next(output.glob("daglite_catalog-*.whl"))

        # Pin the local wheel while letting the extra introduce the catalog dependency.
        (output / "constraints.txt").write_text(
            f"daglite-catalog @ {catalog.as_uri()}\n", encoding="utf-8"
        )
        combined = output / "combined.txt"
        combined.write_text(
            f"-c constraints.txt\ndaglite[catalog] @ {core.as_uri()}\n", encoding="utf-8"
        )
        for name, option, requirement in (
            ("core", "--with", core),
            ("catalog", "--with", catalog),
            ("both", "--with-requirements", combined),
        ):
            session.run(
                "uv",
                "run",
                "--isolated",
                "--no-project",
                option,
                requirement,
                "python",
                "-I",
                "tests/wheel_smoke.py",
                name,
                catalog.as_uri(),
            )


@nox_uv.session(uv_groups=["type_check"], uv_all_packages=True, uv_all_extras=True)
def check(session: nox.Session) -> None:
    """Check both source packages with ty."""
    session.run("ty", "check", "src", "packages/daglite-catalog/src")


@nox_uv.session(uv_only_groups=["lint"])
def lint(session: nox.Session) -> None:
    """Apply available Ruff fixes and format the project in place."""
    session.run("ruff", "check", "--fix", ".")
    session.run("ruff", "format", ".")


@nox_uv.session(name="lint-check", uv_only_groups=["lint"])
def lint_check(session: nox.Session) -> None:
    """Check lint and formatting without changing files."""
    session.run("ruff", "check", ".")
    session.run("ruff", "format", "--check", ".")


@nox_uv.session(name="pre-commit", uv_groups=["dev"], uv_all_packages=True, uv_all_extras=True)
def pre_commit(session: nox.Session) -> None:
    """Run the configured hooks on all files (with optional arguments)."""
    session.run("pre-commit", "run", "--all-files", *session.posargs)


# @nox_uv.session(name="docs-build", uv_groups=["docs"])
# def docs_build(session: nox.Session) -> None:
#     """Build the documentation with Sphinx."""
#     session.run("mkdocs", "build", *session.posargs)


# @nox_uv.session(name="docs-serve", uv_groups=["docs"])
# def docs_serve(session: nox.Session) -> None:
#     """Serve the documentation locally with live-reload."""
#     session.run("mkdocs", "serve", *session.posargs)


if __name__ == "__main__":
    nox.main()
