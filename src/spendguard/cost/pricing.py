"""PricingTable -- loads per-provider model pricing from config/pricing_<provider>.json.

Adding a new provider's prices later is a new config/pricing_<provider>.json
file, not a code change here. Keys starting with "_" (e.g. "_note") are
metadata, not models, and are skipped when loading.
"""
from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Optional

from ..exceptions import PricingDataError

_STALENESS_DAYS = 90
_log = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


@dataclass(frozen=True)
class ModelPrice:
    input_per_million: float
    output_per_million: float


class PricingTable:
    def __init__(self, config_dir: Optional[Path] = None) -> None:
        self._config_dir = config_dir if config_dir is not None else DEFAULT_CONFIG_DIR
        self._cache: Dict[str, Dict[str, ModelPrice]] = {}

    def _load_provider(self, provider: str) -> Dict[str, ModelPrice]:
        if provider in self._cache:
            return self._cache[provider]

        path = self._config_dir / f"pricing_{provider}.json"
        if not path.exists():
            raise PricingDataError(f"no pricing config for provider '{provider}' (looked for {path})")

        raw = json.loads(path.read_text(encoding="utf-8"))

        version_date_str = raw.get("_version_date")
        if version_date_str:
            try:
                version_date = datetime.strptime(version_date_str, "%Y-%m-%d").date()
                age_days = (date.today() - version_date).days
                if age_days > _STALENESS_DAYS:
                    warnings.warn(
                        f"SpendGuard: {provider} pricing data is {age_days} days old "
                        f"(last verified {version_date_str}). Cost estimates may be inaccurate "
                        f"if {provider} has changed their prices. Update config/pricing_{provider}.json "
                        f"or pass a custom config_dir to PricingTable().",
                        stacklevel=3,
                    )
            except ValueError:
                _log.debug("Could not parse _version_date '%s' in pricing_%s.json", version_date_str, provider)

        prices = {
            model: ModelPrice(
                input_per_million=entry["input_per_million"],
                output_per_million=entry["output_per_million"],
            )
            for model, entry in raw.items()
            if not model.startswith("_")
        }
        self._cache[provider] = prices
        return prices

    def get_price(self, provider: str, model: str) -> ModelPrice:
        prices = self._load_provider(provider)
        if model not in prices:
            raise PricingDataError(f"unknown model '{model}' for provider '{provider}'")
        return prices[model]
