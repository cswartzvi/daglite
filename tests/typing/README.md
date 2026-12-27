# Typing tests

Run the shared test runner from the repository root to check both packages with
Pyright, mypy, Pyrefly, and ty.

```sh
uv run nox -s test-3.13 -- tests/typing/test_typing.py
```

- [assert_type_all.py](assert_type_all.py) checks the workflow API and how catalog
  values pass into tasks.
- [Catalog fixtures](../../packages/daglite-catalog/tests/typing/) check that
  validated fields retain their native pandas and Polars types. The runner skips
  the Polars fixture when Polars is unavailable.

Register new fixtures in [test_typing.py](test_typing.py). For assertions specific
to one checker, use `assert_type_<checker>.py` next to the runner.

