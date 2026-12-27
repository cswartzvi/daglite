"""Check the installed wheels outside the checkout's import path via Nox."""

import json
import sys
from importlib import import_module
from importlib.metadata import distribution
from importlib.util import find_spec


def check_install(variant: str, catalog_uri: str) -> None:
    """Exercise the public imports for a single isolated installation."""
    assert find_spec("daglite.integrations") is None
    if variant == "catalog":
        assert find_spec("daglite.tasks") is None
        assert find_spec("daglite.cli") is None
    else:
        from daglite import task

        @task
        def square(value: int) -> int:
            return value * value

        assert square(3) == 9

    if variant == "core":
        assert find_spec("daglite.catalog") is None
        assert find_spec("pydantic") is None
        return

    catalog = distribution("daglite-catalog")
    origin = catalog.read_text("direct_url.json")
    installed_from = json.loads(origin)["url"] if origin else "a package index"
    assert installed_from == catalog_uri, f"Expected {catalog_uri}, installed from {installed_from}"

    from daglite.catalog import Catalog
    from daglite.catalog import catalog_field

    class Data(Catalog):
        value: int = catalog_field(reader=lambda ctx: ctx["value"])

    assert Data.load({"value": "21"}).value == 21
    assert find_spec("daglite.catalog.integrations") is None
    assert all(find_spec(name) is None for name in ("pandas", "pandera", "polars"))
    try:
        import_module("daglite.catalog.pandera")
    except ImportError as exc:
        assert "pip install 'daglite-catalog[pandera]'" in str(exc), str(exc)
    else:
        raise AssertionError("The Pandera integration loaded without Pandera")

    if variant == "both":
        core_files = distribution("daglite").files
        catalog_files = catalog.files
        assert core_files and catalog_files
        assert set(core_files).isdisjoint(catalog_files)


if __name__ == "__main__":
    check_install(sys.argv[1], sys.argv[2])
