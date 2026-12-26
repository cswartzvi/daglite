"""Metadata shared by task execution and synchronous hooks."""

from dataclasses import KW_ONLY
from dataclasses import dataclass
from dataclasses import field
from uuid import UUID


@dataclass(frozen=True)
class TaskMetadata:
    """
    Describes one task invocation across all of its attempts and yields.

    Attributes:
        id: Unique identifier shared by all attempts of this invocation.
        name: Rendered task name, including the map index when applicable.
        backend: Backend running this invocation, including `"inline"` for direct calls
            outside a worker or submission.
        inputs: Arguments bound to parameter names, including defaults. If binding
            fails, this contains the original keyword arguments.
        description: Optional description of the task.
        map_index: Zero-based position in a map or gather operation, if any.
        parent_id: ID of the task active when this invocation began, if any.
        is_async: Whether the function is a coroutine or an async generator function.
        is_generator: Whether the function is a sync or async generator function.
    """

    id: UUID
    name: str
    backend: str

    _: KW_ONLY
    inputs: dict[str, object] = field(default_factory=dict)
    description: str | None = None
    map_index: int | None = None
    parent_id: UUID | None = None
    is_async: bool = False
    is_generator: bool = False
