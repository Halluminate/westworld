"""Dates in task statements read "December 4, 2025", not "December 04, 2025"."""

from datetime import datetime

import pytest

from westworld.noodle_flights import (
    basic_flight_search,
    flight_search_budget,
    flight_search_cheapest,
    flight_search_roundtrip,
    natural_airline_search_simple,
)
from westworld.travelpedia import basic_flight_search as travelpedia_flight_search
from westworld.travelpedia import hotel_search


@pytest.mark.parametrize(
    "format_date",
    [
        pytest.param(hotel_search._format_date_for_task, id="travelpedia.hotel_search"),
        pytest.param(travelpedia_flight_search._format_date_for_task, id="travelpedia.basic_flight_search"),
        pytest.param(flight_search_cheapest._format_date_for_display, id="noodle_flights.flight_search_cheapest"),
        pytest.param(flight_search_roundtrip._format_date_for_display, id="noodle_flights.flight_search_roundtrip"),
        pytest.param(
            natural_airline_search_simple._format_date_display, id="noodle_flights.natural_airline_search_simple"
        ),
    ],
)
def test_iso_date_has_no_leading_zero(format_date):
    assert format_date("2025-12-04") == "December 4, 2025"
    assert format_date("2026-01-15") == "January 15, 2026"


@pytest.mark.parametrize(
    "module",
    [
        pytest.param(basic_flight_search, id="noodle_flights.basic_flight_search"),
        pytest.param(flight_search_budget, id="noodle_flights.flight_search_budget"),
    ],
)
def test_datetime_has_no_leading_zero(module):
    assert module._format_date_for_task(datetime(2025, 12, 4)) == "December 4, 2025"
    assert module._format_date_for_task(datetime(2026, 1, 15)) == "January 15, 2026"


def test_hotel_task_statement():
    task = "Set check-in to {checkin} and check-out to {checkout}."
    values = {"checkin": "2025-12-04", "checkout": "2025-12-07"}
    expected = "Set check-in to December 4, 2025 and check-out to December 7, 2025."
    assert hotel_search._render_task(task, values) == expected
