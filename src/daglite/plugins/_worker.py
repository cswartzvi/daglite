"""Plugin initialization errors shared with process backends."""


class WorkerPluginError(RuntimeError):
    """A named plugin could not initialize in a process worker."""
