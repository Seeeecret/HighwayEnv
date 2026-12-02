"""Fixed and dynamic risk-based action screening with a deterministic fallback."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import FilterConfig, RiskConfig


class ActionFilter:
    def __init__(self, filter_config: FilterConfig, risk_config: RiskConfig) -> None:
        self.filter_config = filter_config
        self.risk_config = risk_config

    def select(self, report: dict[str, Any], mode: str | None = None) -> dict[str, Any]:
        mode = mode or self.filter_config.mode
        legal = list(report.get("legal", []))
        actions = report.get("actions", {})
        if mode == "none" or not legal:
            return {
                "mode": mode,
                "allowed": legal,
                "blocked": [],
                "threshold": None,
                "fallback": False,
                "safe_set_empty": False,
                "scores": {action: float(actions[action]["risk"]) for action in legal if action in actions},
            }

        if mode == "fixed_ttc":
            scores = {
                action: float(actions[action]["components"][0])
                for action in legal
                if action in actions
            }
            threshold = self.risk_config.ttc_tau0
        elif mode == "fixed_multi":
            scores = {action: float(actions[action]["risk"]) for action in legal if action in actions}
            threshold = self.risk_config.tau0
        elif mode == "dynamic_multi":
            scores = {action: float(actions[action]["risk"]) for action in legal if action in actions}
            threshold = float(
                np.clip(
                    self.risk_config.tau0
                    - self.risk_config.alpha * report.get("density", 0.0)
                    - self.risk_config.beta * report.get("uncertainty", 0.0),
                    self.risk_config.tau_min,
                    self.risk_config.tau_max,
                )
            )
        else:
            raise ValueError(f"Unknown screening mode {mode!r}")

        scored = [action for action in legal if action in scores]
        if not scored:
            return {
                "mode": mode,
                "allowed": legal,
                "blocked": [],
                "threshold": threshold,
                "fallback": False,
                "safe_set_empty": False,
                "scores": {},
            }
        safe = [action for action in scored if scores[action] <= threshold]
        safe_set_empty = not safe
        if safe_set_empty:
            best = min(scored, key=lambda action: (scores[action], action))
            allowed = [best]
        else:
            allowed = safe
        blocked = [action for action in legal if action not in allowed]
        return {
            "mode": mode,
            "allowed": allowed,
            "blocked": blocked,
            "threshold": float(threshold),
            "fallback": safe_set_empty,
            "safe_set_empty": safe_set_empty,
            "scores": scores,
        }
