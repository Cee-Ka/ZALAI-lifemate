"""Pytest configuration and test stubs for LifeMate."""

import sys
import types

# Ensure zaic_tools stub exists if official SDK data directory is not present
try:
    import zaic_tools
except ImportError:
    zaic_tools = types.ModuleType("zaic_tools")

    class ToolEnv:
        def __init__(self, *args, **kwargs):
            pass

        def get_tool_calls(self):
            return []

        def get_state_hash(self):
            return ""

    zaic_tools.ToolEnv = ToolEnv
    sys.modules["zaic_tools"] = zaic_tools
