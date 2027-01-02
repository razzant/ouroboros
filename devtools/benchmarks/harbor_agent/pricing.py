"""Explicit token prices for a Harbor job whose container cannot fetch a catalog."""

from __future__ import annotations

from typing import Any, Mapping

from ouroboros.manual_pricing import RATES, SETTING_KEY, pinned, route_price_source
from ouroboros.provider_models import parse_model_route


def _checked(rates: Mapping[str, Any] | None) -> dict[str, float]:
    # Even though the product can settle a read-only call without a write rate, it cannot reserve a prompt
    # without one. A benchmark asking to track paid calls also needs at least one nonzero rate.
    tariff = pinned(rates) if isinstance(rates, Mapping) and set(rates) == set(RATES) else None
    if not tariff or not any(tariff):
        raise ValueError(f"Supply {','.join(f'{name}=USD' for name in RATES)} per million tokens, "
                         "all finite and nonnegative with at least one positive rate")
    return dict(zip(RATES, tariff))


def model_price(text: str) -> dict[str, float]:
    """Parse PostTrainBench's --model-price syntax, with each rate named exactly once."""
    pairs = [part.partition("=") for part in text.split(",")]
    rates = {name.strip(): value for name, _, value in pairs}
    if len(rates) != len(pairs):
        raise ValueError("Specify each model price once")
    return _checked(rates)


def price_settings(model: str, rates: Mapping[str, Any] | None, *,
                   settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a server_settings entry for one served model, or raise ValueError before Harbor starts.

    Pass the container's connection settings for a custom endpoint. Only the tariff enters the job.
    A catalog that prices an actual call still takes precedence, as in the product.
    """
    entry = {SETTING_KEY: {model: _checked(rates)}}
    route = parse_model_route(model)
    if (not route.valid or route.connection or not route.model.strip()
            or route_price_source(route.kind, model, {**(settings or {}), **entry}) != "manual"):
        raise ValueError("A manual price cannot be applied to this model route in Harbor")
    return entry
