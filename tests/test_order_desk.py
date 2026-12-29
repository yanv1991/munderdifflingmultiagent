"""Tests for the order desk tools and agent flow. They need no API key.

Run from the repository root: python -m pytest tests
"""
import json
import sys
from pathlib import Path

import pytest
from smolagents import Model
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction
from sqlalchemy import create_engine

PROJECT = Path(__file__).resolve().parents[1] / "project"
sys.path.insert(0, str(PROJECT))

import project_starter as ps  # noqa: E402

DAY = "2025-04-01"


@pytest.fixture(autouse=True)
def fresh_database(tmp_path, monkeypatch):
    monkeypatch.chdir(PROJECT)  # the starter code reads its CSV files by relative path
    monkeypatch.setattr(ps, "db_engine", create_engine(f"sqlite:///{tmp_path}/test.db"))
    ps.init_database(ps.db_engine)
    ps.start_order_record(DAY)


def quote(*lines, need_by="2025-04-15", day=DAY):
    for name, quantity in lines:
        if name in ps.CATALOG and quantity > 0:
            ps.check_stock(name, quantity, "sheet", day, need_by)
    items = [{"item_name": name, "quantity": quantity} for name, quantity in lines]
    return json.loads(ps.price_order(items, day, need_by))


def test_sale_from_stock_changes_cash_and_stock_once():
    cash, stock = ps.get_cash_balance(DAY), ps.units_in_stock("Cardstock", DAY)
    result = quote(("Cardstock", 100))
    assert (result["bulk_discount"], result["total"]) == ("5%", 14.25)
    ps.order_restock(result["quote_id"])
    booked = json.loads(ps.record_sale(result["quote_id"]))
    assert booked["total_charged"] == 14.25
    assert booked["booked"][0]["delivery_date"] == DAY
    assert "already booked" in ps.record_sale(result["quote_id"])
    assert ps.get_cash_balance(DAY) == pytest.approx(cash + 14.25)
    assert ps.units_in_stock("Cardstock", DAY) == stock - 100


def test_discount_follows_total_units():
    small = quote(("Cardstock", 99))
    assert small["bulk_discount"] == "0%"
    assert "starts at 100 units" in small["discount_note"]
    assert quote(("Cardstock", 100))["bulk_discount"] == "5%"
    assert quote(("Cardstock", 500), ("Colored paper", 500))["bulk_discount"] == "10%"


def test_shortfall_and_top_up_are_ordered_once():
    # 272 A4 sheets in stock, minimum 135.
    result = quote(("A4 paper", 500))
    assert result["lines"][0]["delivery_date"] == "2025-04-05"
    ps.order_restock(result["quote_id"])
    ps.order_restock(result["quote_id"])
    ps.record_sale(result["quote_id"])
    # The top-up cannot be sold before it arrives.
    assert ps.units_in_stock("A4 paper", DAY) == 0
    assert ps.units_in_stock("A4 paper", "2025-04-05") == 135

    # A second order while that top-up is on its way buys its own units.
    second = quote(("A4 paper", 50))
    assert second["lines"][0]["delivery_date"] == "2025-04-02"
    ps.start_order_record("2025-04-02")
    third = quote(("A4 paper", 50), day="2025-04-02")
    ps.order_restock(third["quote_id"])
    ps.record_sale(third["quote_id"])
    assert ps.units_in_stock("A4 paper", ps.ALL_DATES) == 135


def test_item_outside_inventory_is_bought_for_the_order_only():
    result = quote(("Matte paper", 300))
    ps.order_restock(result["quote_id"])
    ps.record_sale(result["quote_id"])
    assert ps.units_in_stock("Matte paper", ps.ALL_DATES) == 0


def test_line_that_would_arrive_late_is_not_quoted():
    result = quote(("A4 paper", 10000), ("Cardstock", 100), need_by="2025-04-05")
    assert [line["item_name"] for line in result["lines"]] == ["Cardstock"]
    assert "2025-04-08" in result["not_quoted"][0]["reason"]
    summary = ps.booking_summary()
    assert "No items were booked" in summary and "Not filled: A4 paper. 10000 units" in summary
    assert quote(("A4 paper", 10000), need_by="2025-04-05")["quote_id"] is None


def test_unaffordable_restock_is_not_sold():
    ps.create_transaction("Cardstock", "stock_orders", 0, ps.get_cash_balance(DAY) - 10, DAY)
    result = quote(("A4 paper", 5000))
    assert "could not secure" in ps.order_restock(result["quote_id"])
    booked = json.loads(ps.record_sale(result["quote_id"]))
    assert booked["booked"] == [] and booked["not_booked"]


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="Glossy paper"):
        quote(("A4 glossy paper", 10))
    with pytest.raises(ValueError, match="whole number"):
        quote(("Cardstock", -5))
    with pytest.raises(ValueError, match="request_date must be"):
        quote(("Cardstock", 5), day="2025-05-01")


@pytest.mark.parametrize("wording, expected", [
    ("A4 glossy paper", "Glossy paper"),
    ("heavy cardstock (white)", "Cardstock"),
    ("standard printing paper", "Standard copy paper"),
    ("table napkins (white)", "Paper napkins"),
    ("decorative washi tape", "Decorative adhesive tape (washi tape)"),
])
def test_match_item(wording, expected):
    assert json.loads(ps.match_item(wording))[0]["item_name"] == expected


def test_past_quotes_fall_back_to_single_terms():
    assert "No similar" not in ps.search_past_quotes(["cardstock", "word-that-never-appears"])


def test_model_never_sends_stop():
    model = ps.NoStopOpenAIServerModel(
        model_id=ps.MODEL_ID, api_base=ps.API_BASE, api_key="unused",
        extra_body={"reasoning_effort": "none"},
    )
    kwargs = model._prepare_completion_kwargs(messages=[], stop_sequences=["Observation:"])
    assert "stop" not in kwargs


class ScriptedModel(Model):
    """Plays back tool calls in order, in place of a real language model."""

    def __init__(self, script):
        super().__init__(model_id="scripted")
        self.script = iter(script)

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        step = next(self.script)
        if isinstance(step, Exception):
            raise step
        name, arguments = step
        assert name in [tool.name for tool in tools_to_call_from], f"{name} is not available to this agent"
        call = ChatMessageToolCall(
            id="call", type="function", function=ChatMessageToolCallFunction(name=name, arguments=arguments)
        )
        return ChatMessage(role="assistant", content="", tool_calls=[call])


def test_order_passes_through_all_four_agents():
    line = {"item_name": "A4 paper", "quantity": 500}
    dates = {"request_date": DAY, "need_by_date": "2025-04-15"}
    model = ScriptedModel([
        ("inventory_agent", {"task": "check"}),
        ("match_item", {"description": "A4 white paper"}),
        ("check_stock", {**line, "measure": "sheet", **dates}),
        ("final_answer", {"answer": "restock"}),
        ("quote_agent", {"task": "price"}),
        ("search_past_quotes", {"search_terms": ["A4 paper"]}),
        ("price_order", {"items": [line], **dates}),
        ("final_answer", {"answer": "Q1"}),
        ("inventory_agent", {"task": "restock Q1"}),
        ("order_restock", {"quote_id": "Q1"}),
        ("final_answer", {"answer": "done"}),
        ("fulfillment_agent", {"task": "book Q1"}),
        ("record_sale", {"quote_id": "Q1"}),
        ("finance_report", {"request_date": DAY}),
        ("final_answer", {"answer": "booked"}),
        ("final_answer", {"answer": "Thank you for your order."}),
    ])
    reply = ps.handle_customer_request(ps.build_order_desk(model), "500 sheets of A4", DAY)
    assert reply.startswith("Thank you for your order.")
    assert "500 x A4 paper, $23.75, delivery by 2025-04-05" in reply
    assert "5% bulk discount applied" in reply


def test_reams_and_packs():
    checked = json.loads(ps.check_stock("Standard copy paper", 500, "ream", DAY, "2025-04-15"))
    assert checked["units_needed"] == 250000
    with pytest.raises(ValueError, match="250000"):
        ps.price_order([{"item_name": "Standard copy paper", "quantity": 500}], DAY, "2025-04-15")
    assert "how many" in ps.check_stock("Envelopes", 50, "pack", DAY, "2025-04-15")
    assert "Not filled: Envelopes" in ps.booking_summary()


@pytest.mark.parametrize("wording", ["balloons", "tickets", "cardboard for signage", "A3 paper"])
def test_products_we_do_not_sell_have_no_match(wording):
    assert "not sold" in ps.match_item(wording)


def test_sale_needs_the_restock_step_first():
    result = quote(("Cardstock", 100))
    with pytest.raises(ValueError, match="restock"):
        ps.record_sale(result["quote_id"])


def test_unfinished_order_is_sent_back():
    line = {"item_name": "Cardstock", "quantity": 100}
    dates = {"request_date": DAY, "need_by_date": "2025-04-15"}
    model = ScriptedModel([
        ("inventory_agent", {"task": "check"}),
        ("check_stock", {**line, "measure": "sheet", **dates}),
        ("final_answer", {"answer": "in stock"}),
        ("quote_agent", {"task": "price"}),
        ("final_answer", {"answer": "no quote made"}),  # rejected: nothing was priced
        ("price_order", {"items": [line], **dates}),
        ("final_answer", {"answer": "Q1"}),
        ("final_answer", {"answer": "Please confirm."}),  # rejected: nothing was booked
        ("inventory_agent", {"task": "restock Q1"}),
        ("order_restock", {"quote_id": "Q1"}),
        ("final_answer", {"answer": "done"}),
        ("fulfillment_agent", {"task": "book Q1"}),
        ("record_sale", {"quote_id": "Q1"}),
        ("final_answer", {"answer": "booked"}),
        ("final_answer", {"answer": "Your order is booked."}),
    ])
    reply = ps.handle_customer_request(ps.build_order_desk(model), "100 sheets of cardstock", DAY)
    assert reply.startswith("Your order is booked.")
    assert "Total charged: $14.25" in reply


def test_failed_model_call_is_reported_without_a_false_booking():
    order_desk = ps.build_order_desk(ScriptedModel([RuntimeError("service down")]))
    reply = ps.handle_customer_request(order_desk, "500 sheets of A4", DAY)
    assert "service down" not in reply
    assert "No items were booked" in reply
