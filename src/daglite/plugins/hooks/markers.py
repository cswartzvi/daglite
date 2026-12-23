"""
Declares pluggy markers daglite's hook specs and implementations.

For more information, please see: https://pluggy.readthedocs.io/en/stable/#marking-hooks.
"""

import pluggy

from daglite.plugins._decorators import HOOK_NAMESPACE as HOOK_NAMESPACE
from daglite.plugins._decorators import hook_impl as hook_impl

hook_spec = pluggy.HookspecMarker(HOOK_NAMESPACE)
