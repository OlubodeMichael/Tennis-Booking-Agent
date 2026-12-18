import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from tennis_booking.browser import BookingBrowser
from tennis_booking.workflow import (
    BookingState,
    BrowserDecision,
    BrowserNavigationError,
    browser_arguments,
    build_workflow,
)

FACILITY_URL = "https://courts.example.test/tennis"
BOOKING_URL = "https://bookings.example.test/courts"
BOOKING_LINK = f'- link "Online" [ref=e66]:\n  - /url: {BOOKING_URL}'
SEARCH_BUTTON = '- button "Search Now" [ref=e8]'
OPEN_SLOT = "Court 2, 3:00 PM — Available"


class FakePlaywright:
    def __init__(self, *, new_tab: bool = True, tabs_opened: int = 1):
        self.new_tab = new_tab
        self.tabs_opened = tabs_opened
        self.current = 0
        self.booking_tabs = 0
        self.clicks = []
        self.results_shown = False

    async def call_tool(self, name, args):
        if name == "browser_navigate":
            content = ""
        elif name == "browser_tabs":
            if args["action"] == "select":
                self.current = args["index"]
            entries = [FACILITY_URL, *([BOOKING_URL] * self.booking_tabs)]
            content = "### Result\n" + "\n".join(
                f"- {index}: {'(current) ' if index == self.current else ''}[Court page]({url})"
                for index, url in enumerate(entries)
            )
        elif name == "browser_click":
            self.clicks.append(args["target"])
            if args["target"] == "e66" and self.new_tab:
                self.booking_tabs += self.tabs_opened
            if args["target"] == "e8":
                assert self.current == 1
                self.results_shown = True
            content = ""
        elif name == "browser_snapshot":
            if self.current == 0:
                url, page = FACILITY_URL, BOOKING_LINK
                if self.clicks:
                    page = page.replace("[ref=e66]", "[active] [ref=e66]")
            elif self.results_shown:
                url, page = BOOKING_URL, f"- row: {OPEN_SLOT}"
            else:
                url, page = BOOKING_URL, SEARCH_BUTTON
            content = f"### Page\n- Page URL: {url}\n### Snapshot\n```yaml\n{page}\n```"
        else:
            raise AssertionError(f"Unexpected tool: {name}")
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=content)])


def choose_action(messages):
    snapshot = messages[-1][1]
    if OPEN_SLOT in snapshot:
        return BrowserDecision(action="report_slots", target=None, value=None, reason="Slot shown", slots=[OPEN_SLOT])
    if SEARCH_BUTTON in snapshot:
        return BrowserDecision(action="click", target="e8", value=None, reason="Search for times", slots=[])
    return BrowserDecision(action="click", target="e66", value=None, reason="Open the booking page", slots=[])


def run_graph(client, decision=choose_action, approve=True):
    async def run():
        graph = build_workflow(BookingBrowser(client), RunnableLambda(decision))
        config = {"configurable": {"thread_id": "test"}, "recursion_limit": 40}
        initial: BookingState = {
            "venue_name": "Test courts",
            "booking_url": FACILITY_URL,
            "requested_date": None,
            "requested_time": None,
            "action_count": 0,
            "seen_actions": [],
        }
        paused = await graph.ainvoke(initial, config=config)
        assert paused["__interrupt__"]
        assert not client.clicks
        return await graph.ainvoke(Command(resume=approve), config=config)
    return asyncio.run(run())


def test_new_tab_is_selected_before_model_reads_again():
    client = FakePlaywright()
    result = run_graph(client)

    assert client.clicks == ["e66", "e8"]
    assert client.booking_tabs == 1
    assert client.current == 1
    assert result["current_url"] == BOOKING_URL
    assert result["slots"] == [OPEN_SLOT]
    assert result["action_count"] == 2


def test_same_click_on_unchanged_page_stops():
    client = FakePlaywright(new_tab=False)
    result = run_graph(client)
    assert client.clicks == ["e66"]
    assert "unchanged page" in result["message"]


def test_several_new_tabs_are_handed_off_without_reclicking():
    client = FakePlaywright(tabs_opened=2)
    result = run_graph(client)
    assert client.clicks == ["e66"]
    assert "several tabs" in result["message"]


def test_unverified_time_is_not_reported():
    client = FakePlaywright()
    result = run_graph(
        client,
        lambda _: BrowserDecision(
            action="report_slots",
            target=None,
            value=None,
            reason="Invented slot",
            slots=["Court 2, 3:00 PM — Available"],
        ),
    )
    assert not result.get("slots")
    assert "could not verify" in result["message"]
    assert not client.clicks


def test_final_booking_control_is_handed_off():
    state = {
        "booking_url": BOOKING_URL,
        "page_snapshot": '- button "Confirm reservation" [ref=e19]',
        "decision": {"action": "click", "target": "e19", "value": None},
    }
    with pytest.raises(BrowserNavigationError, match="review"):
        browser_arguments(state)


def test_date_filter_uses_the_requested_date():
    state = {
        "requested_date": "2027-01-09",
        "page_snapshot": '- textbox "Date" [ref=e12]',
        "decision": {"action": "fill_date", "target": "e12", "value": "01/09/2027"},
    }
    assert browser_arguments(state) == (
        "browser_type",
        {"target": "e12", "text": "01/09/2027", "submit": False},
    )
    state["decision"]["value"] = "01/10/2027"
    with pytest.raises(BrowserNavigationError, match="matching search filter"):
        browser_arguments(state)


def test_declining_skips_browser_navigation():
    result = run_graph(FakePlaywright(), approve=False)
    assert result["message"] == "Browser inspection cancelled."
    assert "current_url" not in result
