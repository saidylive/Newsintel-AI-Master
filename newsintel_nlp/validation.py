"""Validation for numeric event extraction output."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


class NumericEventValidator:
    """Ensure extracted events contain explicit numeric values."""

    rejection_reason = "No explicit numeric event value found after validation."

    def validate(self, extraction_result: dict[str, Any]) -> dict[str, Any]:
        result = deepcopy(extraction_result)
        if not result.get("has_event"):
            return {
                "has_event": False,
                "events": [],
                "rejection_reason": result.get("rejection_reason") or self.rejection_reason,
            }

        events = result.get("events")
        if not isinstance(events, list) or not events:
            return {"has_event": False, "events": [], "rejection_reason": self.rejection_reason}

        valid_events = []
        for event in events:
            if self._event_has_numeric_value(event):
                valid_events.append(event)

        if not valid_events:
            return {"has_event": False, "events": [], "rejection_reason": self.rejection_reason}

        result["has_event"] = True
        result["events"] = valid_events
        result["rejection_reason"] = None
        return result

    def _event_has_numeric_value(self, event: Any) -> bool:
        if not isinstance(event, dict):
            return False
        values = event.get("values")
        if isinstance(values, list):
            return any(self._value_has_number(value) for value in values)
        metrics = event.get("metrics")
        if isinstance(metrics, dict):
            return any(value is not None for value in metrics.values())
        return False

    @staticmethod
    def _value_has_number(value: Any) -> bool:
        if not isinstance(value, dict):
            return False
        return value.get("numeric_value") is not None or value.get("normalized_value") is not None
