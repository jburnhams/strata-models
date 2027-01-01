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

    priced = client.post("/api/list-cost", json=dict(model="paid", **usage)).json()
    assert priced["list_cost_usd"] == pytest.approx(2.0 + 1.0 + 0.2)  # the price outside the promotion
    for unpriced in ("plan", "unknown"):
        assert client.post("/api/list-cost", json=dict(model=unpriced)).json()["list_cost_usd"] is None
