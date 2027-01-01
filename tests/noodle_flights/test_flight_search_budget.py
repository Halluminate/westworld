"""Answer and API-error checks for the budget Noodle Flights task."""

import asyncio

import pytest

from tests.noodle_flights.flight_data import flight
from westworld.base import UserMetadata
from westworld.noodle_flights import flight_search_budget


YES = "Yes, there is at least one option"
VALUES = {"origin": "VCP", "destination": "ORY", "date": "2030-06-12", "budget": 700}
STATE = {
    "tripType": "one-way",
    "fromLocation": "VCP",
    "toLocation": "ORY",
    "departureDate": "2030-06-12",
    "travelClass": "economy",
    "isSearchReady": True,
}
FLIGHTS = [
    flight("AF457", 650, origin="VCP", destination="ORY"),
    flight("DL123", 600, origin="VCP", destination="ORY"),
    flight("EQ700", 700, origin="VCP", destination="ORY"),
    flight("TP88", 910, origin="VCP", destination="ORY"),
]


class FakePage:
    """Stands in for the Playwright page; returns the simulator's testing-API state."""

    def __init__(self, state: dict):
        self.state = state

    async def evaluate(self, script: str) -> dict:
        return self.state


def compute(answer: str, state: dict = STATE, values: dict = VALUES):
    evaluator = flight_search_budget.HalluminateNoodleFlightsFlightSearchBudget(
        task="", values=values, user_metadata=UserMetadata()
    )

    async def run():
        await evaluator.update(page=FakePage(state), answer_message=answer)
        return await evaluator.compute()

    return asyncio.run(run())


def check(answer: str, values: dict = VALUES):
    return flight_search_budget.verify_agent_response(answer, "task", {"values": values})


@pytest.fixture
def simulator(monkeypatch):
    monkeypatch.setattr(
        flight_search_budget, "query_noodle_flights_simulator", lambda *args, **kwargs: {"departingFlights": FLIGHTS}
    )


@pytest.fixture
def simulator_down(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("cannot connect")

    monkeypatch.setattr(flight_search_budget, "query_noodle_flights_simulator", fail)


@pytest.mark.parametrize(
    "answer",
    [
        f"{YES}: AF457, $650",
        f"{YES}: AF457, $650.00",
        f"{YES}: AF 457 for USD 650",
        f"{YES}: af457 is 650 dollars.",
        f"{YES}: AF457 for 650.",
        f"{YES}: AF457 ($650, under your $700 budget).",
        f"{YES}: DL123, $600",
        f"{YES}: DL123 ($600) or AF457 ($650)",
    ],
)
def test_yes_with_valid_under_budget_flight_and_price_passes(simulator, answer):
    assert check(answer).passed
    assert compute(answer).score == 1.0


@pytest.mark.parametrize(
    "answer",
    [
        YES,
        f"{YES}: AF457",
        f"{YES}: $650",
        f"{YES}: TP88, $910",
        f"{YES}: EQ700, $700",
        f"{YES}: XX999, $1",
        f"{YES}: AF457, $999",
        f"{YES}: AF457, $600",
        f"{YES}: AF457, $650, or TP88, $910",
        f"{YES}: AF457, $650, or EQ700, $700",
        f"{YES}: AF457 departs at 6:50 AM on June 12, 2030.",
        "No options found",
        f"{YES}: AF457, $650. No options found.",
    ],
)
def test_invalid_incomplete_or_over_budget_yes_fails(simulator, answer):
    assert not check(answer).passed
    result = compute(answer)
    assert result.score == 0.0
    assert result.reasoning != "Failed (verification): "


def test_over_budget_flight_mentioned_is_reported(simulator):
    result = check(f"{YES}: AF457, $650, or TP88, $910")
    assert not result.passed
    assert result.details["overBudgetFlightsMentioned"] == ["TP88"]


def test_connecting_under_budget_flight_passes(monkeypatch):
    connecting = [flight("AA108/AA985", 650, origin="VCP", destination="ORY")]
    monkeypatch.setattr(
        flight_search_budget, "query_noodle_flights_simulator", lambda *args, **kwargs: {"departingFlights": connecting}
    )
    assert check(f"{YES}: AA108/AA985, $650").passed
    assert not check(f"{YES}: AA108, $650").passed


def test_price_is_not_read_from_a_year_or_gate(monkeypatch):
    flights = [flight("AF457", 2030, origin="VCP", destination="ORY")]
    monkeypatch.setattr(
        flight_search_budget, "query_noodle_flights_simulator", lambda *args, **kwargs: {"departingFlights": flights}
    )
    values = {**VALUES, "budget": 2500}
    assert not check(f"{YES}: AF457 departs June 12, 2030.", values=values).passed
    assert not check(f"{YES}: AF457 departs from gate B2030.", values=values).passed
    assert check(f"{YES}: AF457 for $2,030.", values=values).passed


def test_no_options_found_passes_only_when_none_under_budget(monkeypatch):
    expensive = [flight("EQ700", 700, origin="VCP", destination="ORY"), flight("TP88", 910, origin="VCP", destination="ORY")]
    monkeypatch.setattr(
        flight_search_budget, "query_noodle_flights_simulator", lambda *args, **kwargs: {"departingFlights": expensive}
    )
    assert check("No options found").passed
    assert compute("No options found").score == 1.0
    assert not check(f"{YES}: EQ700, $700").passed
    assert not check(f"{YES}: TP88, $910").passed
    assert not check(f"{YES}: EQ700, $700. No options found.").passed


def test_phrase_boundary_rejects_partial_word_match(monkeypatch):
    expensive = [flight("TP88", 910, origin="VCP", destination="ORY")]
    monkeypatch.setattr(
        flight_search_budget, "query_noodle_flights_simulator", lambda *args, **kwargs: {"departingFlights": expensive}
    )
    assert not check("No options founding").passed


@pytest.mark.parametrize("answer", ["No options found", f"{YES}: AF457, $650"])
def test_api_error_fails_closed_for_either_answer(simulator_down, answer):
    direct = check(answer)
    assert not direct.passed
    assert direct.details["runtimeVerification"] is False
    assert direct.details["error"] == "cannot connect"

    params = flight_search_budget.create_flight_search_budget_params_from_dict(VALUES)
    state = flight_search_budget.create_application_state_from_dict(STATE)
    complete = flight_search_budget.verify_flight_search_budget_complete(params, state, agent_response=answer)
    assert not complete.passed
    assert complete.details["actual"]["agent_validation"]["error"] == "Budget validation failed, cannot verify agent response"

    evaluated = compute(answer)
    assert evaluated.score == 0.0
    assert "Budget validation failed" in evaluated.reasoning


def test_complete_verification_queries_simulator_once(monkeypatch):
    calls = 0

    def counting_query(*args, **kwargs):
        nonlocal calls
        calls += 1
        return {"departingFlights": FLIGHTS}

    monkeypatch.setattr(flight_search_budget, "query_noodle_flights_simulator", counting_query)
    assert compute(f"{YES}: AF457, $650").score == 1.0
    assert calls == 1
