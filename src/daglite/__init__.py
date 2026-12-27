"""Daglite: Lightweight Python framework for building eager task pipelines."""

__version__ = "0.9.0b6"

from pkgutil import extend_path as _extend_path

from daglite import backends
from daglite import settings
from daglite.composers import gather_tasks
from daglite.composers import map_tasks
from daglite.session import async_session
from daglite.session import session
from daglite.tasks import Task
from daglite.tasks import task
from daglite.workflows import workflow

# Editable installs place the two distributions in separate source directories.
__path__ = _extend_path(__path__, __name__)

__all__ = [
    "async_session",
    "backends",
    "gather_tasks",
    "map_tasks",
    "session",
    "settings",
    "task",
    "Task",
    "workflow",
]
