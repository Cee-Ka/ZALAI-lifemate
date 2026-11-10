"""Schema Guard and Execution Timeout Protection for Tool Calling."""

import time
from typing import Any, Dict, List, Optional, Tuple
from src.itn.normalizer import normalize_dict_strings, normalize_nfc, normalize_vietnamese_numbers


class TimeoutGuard:
    """Monitors per-sample elapsed time and alerts when safe cutoff is reached."""

    def __init__(self, max_seconds: float = 24.0):
        self.max_seconds = max_seconds
        self.start_time = time.time()

    def reset(self):
        self.start_time = time.time()

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time

    @property
    def is_timed_out(self) -> bool:
        return self.elapsed >= self.max_seconds

    def check(self):
        if self.is_timed_out:
            raise TimeoutError(f"Execution exceeded safe limit of {self.max_seconds:.1f}s")


class SchemaGuard:
    """Validates, coerces, and sanitizes tool arguments before env.call."""

    def __init__(self, catalog: Optional[Dict[str, Any]] = None):
        self.catalog = catalog or {}
        self._tools_map = {}
        self._build_tools_map()

    def _build_tools_map(self):
        """Index tools by their qualified name '<app>.<tool>'."""
        for app in self.catalog.get("apps", []):
            for tool in app.get("tools", []):
                self._tools_map[tool["name"]] = tool

    def sanitize_arguments(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize unicode strings and coerce obvious type discrepancies."""
        if not isinstance(arguments, dict):
            return {}

        sanitized = normalize_dict_strings(arguments)
        tool_schema = self._tools_map.get(tool_name)
        if not tool_schema:
            return sanitized

        params_schema = tool_schema.get("parameters", {}).get("properties", {})

        for param_name, value in sanitized.items():
            param_meta = params_schema.get(param_name)
            if not param_meta:
                continue

            target_type = param_meta.get("type")

            # Coerce string to integer
            if target_type == "integer" and isinstance(value, str):
                try:
                    numeric = normalize_vietnamese_numbers(value).strip()
                    parsed = float(numeric)
                    if parsed.is_integer():
                        sanitized[param_name] = int(parsed)
                except (ValueError, TypeError):
                    pass

            # Coerce string to float/number
            elif target_type == "number" and isinstance(value, str):
                try:
                    sanitized[param_name] = float(normalize_vietnamese_numbers(value).strip())
                except (ValueError, TypeError):
                    pass

            # Coerce boolean strings ("true", "false")
            elif target_type == "boolean" and isinstance(value, str):
                lower = value.strip().lower()
                if lower in ("true", "1", "yes", "bật"):
                    sanitized[param_name] = True
                elif lower in ("false", "0", "no", "tắt"):
                    sanitized[param_name] = False

        return sanitized

    def validate_and_sanitize(
        self, env: Any, tool_name: str, arguments: Dict[str, Any]
    ) -> Tuple[bool, Dict[str, Any], Optional[str]]:
        """Sanitizes arguments and validates against ToolEnv.validate."""
        clean_args = self.sanitize_arguments(tool_name, arguments)
        val_res = env.validate(tool_name, clean_args)
        if val_res.get("ok"):
            return True, clean_args, None
        return False, clean_args, val_res.get("error")
