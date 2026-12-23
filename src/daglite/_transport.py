"""Nonblocking sends to a bounded queue owned by the coordinator."""

import logging
import pickle
from asyncio import CancelledError
from contextlib import suppress
from dataclasses import dataclass
from queue import Full
from typing import Protocol

logger = logging.getLogger(__name__)
TRANSPORT_DIAGNOSTIC = "_daglite_transport_diagnostic"


class _ProcessQueue(Protocol):
    def put_nowait(self, payload: bytes, /) -> None: ...


@dataclass(frozen=True, slots=True)
class WorkerSender:
    """Serialize in the worker so bad payloads cannot break the queue server."""

    queue: _ProcessQueue
    label: str

    def send(self, message: object) -> None:
        """Drop the incoming message on overflow and keep diagnostics local to the worker."""
        try:
            self.queue.put_nowait(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))
        except (Exception, CancelledError) as exc:
            extra = {TRANSPORT_DIAGNOSTIC: True}
            with suppress(Exception, CancelledError):
                if isinstance(exc, Full):
                    logger.warning(
                        "Worker %s queue is full, dropping message", self.label, extra=extra
                    )
                else:
                    logger.exception("Could not enqueue worker %s", self.label, extra=extra)
