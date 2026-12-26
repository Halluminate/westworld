"""Azora basic checkout: the number of units ordered is part of the score."""

import asyncio
import copy

import pytest

from westworld.azora.basic_checkout import generate_task_config
from westworld.base import instantiate

TASK = (
    "Hey, can you order these AirPods for me? Ship them to {delivery_recipient}. "
    "Use the card ending in {card_ending}. Have it delivered 3-4 days from now. User info: {user_info}"
)
VALUES = {
    "delivery_recipient": "Sharon M Samples",
    "card_ending": "4931",
    "delivery_date": None,
    "delivery_date_formula": "now() + timedelta(days=3)",
    "delivery_date_option_id": "standard",
    "delivery_date_description": "3 days from now",
    "user_info": {
        "GivenName": "Sharon",
        "MiddleInitial": "M",
        "Surname": "Samples",
        "StreetAddress": "2049 Coulter Lane",
        "City": "Richmond",
        "State": "VA",
        "ZipCode": "23222",
        "CCNumber": "XXXXXXXXXXXX4931",
    },
}
STATE = {
    "current_page": "confirmation",
    "address": {"full_name": "Sharon Samples"},
    "payment": {
        "payment_method_id": "card-2",
        "payment_method_type": "credit-card",
        "card_last_four": "4931",
        "name_on_card": "Sharon Samples",
    },
    "shipping": {"selected_option": "standard"},
    "cart": {"items": [{"id": "airpods-pro-2", "price": 199, "quantity": 1}], "total_items": 1},
    "confirmation": {"reached": True, "order_number": "113-0000000-0000000", "confirmation_text_present": True},
}


class FakePage:
    """Stands in for the Playwright page; returns the simulator state."""

    def __init__(self, state: dict):
        self.state = state

    async def evaluate(self, script: str) -> dict:
        return self.state


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    """generate_task_config puts the key in the task URL; any value works here."""
    monkeypatch.setenv("HALLUMINATE_API_KEY", "test")


def score(state: dict):
    config = generate_task_config(
        task=TASK,
        values=copy.deepcopy(VALUES),
        location="San Francisco, CA, United States",
        timezone="UTC",
        url="https://azora.halluminate.ai/",
        timestamp=None,
    )

    async def run():
        evaluator = instantiate(config.eval_config)
        await evaluator.update(page=FakePage(state))
        return await evaluator.compute()

    return asyncio.run(run())


def test_one_unit_passes():
    result = score(STATE)
    assert result.score == 1.0, result.reasoning


@pytest.mark.parametrize("quantity", [0, 2, 3])
def test_wrong_quantity_fails(quantity):
    state = copy.deepcopy(STATE)
    state["cart"]["items"][0]["quantity"] = quantity
    result = score(state)
    assert result.score == 0.0
    assert "cart_quantity_match" in result.reasoning


def test_empty_cart_fails():
    state = copy.deepcopy(STATE)
    state["cart"]["items"] = []
    result = score(state)
    assert result.score == 0.0
    assert "cart_items_missing" in result.reasoning
