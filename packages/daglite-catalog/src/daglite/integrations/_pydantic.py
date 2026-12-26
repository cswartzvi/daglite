"""Use the same supported Pydantic version throughout the optional integrations."""

_INSTALL = (
    "Pydantic >=2.12,<3 is required. Run pip install daglite-catalog "
    "or pip install 'daglite[catalog]'."
)

try:
    from pydantic import ConfigDict as ConfigDict
    from pydantic import GetCoreSchemaHandler as GetCoreSchemaHandler
    from pydantic import InstanceOf as InstanceOf
    from pydantic import PydanticUserError as PydanticUserError
    from pydantic import TypeAdapter as TypeAdapter
    from pydantic import validate_call as validate_call
    from pydantic.version import version_short
except ImportError as exc:
    raise ImportError(_INSTALL) from exc

major, minor = map(int, version_short().split("."))
if major != 2 or minor < 12:
    raise ImportError(_INSTALL)
