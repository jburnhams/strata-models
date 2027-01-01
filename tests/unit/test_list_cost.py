"""`POST /api/list-cost`: usage served elsewhere, priced with this registry's table."""

import pytest
from fastapi.testclient import TestClient

from stratamodels.registry import Registry
from stratamodels.server.app import create_app


def test_usage_is_priced_at_the_models_list_price(scheduler):
    price = [dict(input=1.0, output=2.0, promo=True), dict(input=2.0, output=10.0, cache_read=0.1)]
    scheduler.registry = Registry.from_dict(
        dict(
            roles=dict(chat=dict(model="paid")),
            models=dict(
                paid=dict(runtime="fake", roles=["chat"], vram_gb=0, options=dict(price=price)),
                plan=dict(runtime="fake", roles=["chat"], vram_gb=0),
            ),
        )
    )
    client = TestClient(create_app(scheduler))
    usage = dict(tokens_in=1_000_000, tokens_out=100_000, cache_read=2_000_000)

    def ask(model, *requests):
        return client.post("/api/list-cost", json=dict(model=model, requests=requests)).json()["list_cost_usd"]

    assert ask("paid", usage) == pytest.approx(2.0 + 1.0 + 0.2)  # the price outside the promotion
    assert ask("paid", usage, usage) == pytest.approx(2 * 3.2)
    # A model the service does not serve; the long-context rate applies to the request that crosses it, not to a turn's sum.
    short = dict(tokens_in=200_000)
    assert ask("gpt-6.2-sol", short, short) == pytest.approx(0.8)
    assert ask("gpt-6.2-sol", dict(tokens_in=400_000)) == pytest.approx(1.6)
    for unpriced in ("plan", "unknown"):
        assert ask(unpriced, usage) is None
