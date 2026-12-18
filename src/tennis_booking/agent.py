import asyncio
from datetime import date, time
from urllib.parse import urlsplit

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from tennis_booking.courts import make_model
from tennis_booking.mcp_client import court_search_client


def public_web_url(value: str) -> str:
    """Validate a browser destination's scheme and shape."""
    try:
        parts = urlsplit(value)
        if (
            parts.scheme in {"http", "https"}
            and parts.hostname
            and parts.username is None
            and not any(character.isspace() for character in value)
        ):
            return value
    except ValueError:
        pass
    raise ValueError("Use an HTTP or HTTPS URL without credentials or spaces.")


class Venue(BaseModel):
    name: str
    location: str
    source_url: str = Field(description="Official facility page from the search tool.")
    booking_url: str | None = Field(description="Exact booking URL if the tool found one.")
    price_note: str | None = Field(description="Published pricing, including any restrictions.")

    @property
    def page_url(self) -> str:
        return public_web_url(self.booking_url or self.source_url)


class VenueResults(BaseModel):
    message: str = Field(description="A clarifying question or a short search summary.")
    venues: list[Venue]
    preferences: str = Field(description="The user's accumulated court and budget preferences.")
    requested_date: date | None = Field(description="Requested calendar date, if unambiguous.")
    start_time: time | None = Field(description="Exact venue-local start time, if specified.")


async def choose_venue(initial_request: str | None = None) -> tuple[Venue, VenueResults] | None:
    # Import here so direct booking-page runs don't need a court-search session.
    from langchain.mcp import MCPAdapter

    messages = []
    async with MCPAdapter(court_search_client()) as adapter:
        agent = create_agent(
            model=make_model(),
            tools=await adapter.list_tools(),
            response_format=ToolStrategy(VenueResults),
            system_prompt=(
                "Help the user find real tennis courts. Ask for a city or ZIP code "
                "when location is missing. Use search_courts before listing venues. "
                "Carry forward the user's preferences after clarification. Copy URLs "
                "exactly from the tool. Rates may depend on residency or membership. "
                "Use null for unknown fields and keep unverified availability separate. "
                "Return at most five venues. If a date or time is ambiguous, use null."
            ),
        )
        request = initial_request
        while True:
            if not request:
                request = (await asyncio.to_thread(input, "Court search (or q to exit): ")).strip()
            if request.lower() in {"q", "quit", "exit"}:
                return None
            if not request:
                continue

            result = await agent.ainvoke(
                {"messages": [*messages, HumanMessage(content=request)]},
                config={"recursion_limit": 20},
            )
            messages = result["messages"]
            search = result.get("structured_response")
            if not isinstance(search, VenueResults):
                raise RuntimeError("The search agent did not return usable results.")

            print(search.message)
            venues = []
            tool_text = "\n".join(
                message.text
                for message in messages
                if isinstance(message, ToolMessage)
                and message.name == "search_courts"
                and message.status != "error"
            )
            for venue in search.venues[:5]:
                try:
                    page_url = venue.page_url
                except ValueError:
                    continue
                if page_url in tool_text:
                    venues.append(venue)

            if venues:
                for number, venue in enumerate(venues, start=1):
                    price_note = f" · {venue.price_note}" if venue.price_note else ""
                    print(f"{number}. {venue.name} · {venue.location}{price_note}")
                    print(f"   {venue.page_url}")
                choice = (await asyncio.to_thread(
                    input, "Choose a venue number, refine your search, or enter q: "
                )).strip()
                while choice.isascii() and choice.isdecimal():
                    number = int(choice)
                    if 1 <= number <= len(venues):
                        return venues[number - 1], search
                    print(f"Choose a number from 1 to {len(venues)}.")
                    choice = (await asyncio.to_thread(input, "> ")).strip()

                if choice.lower() in {"q", "quit", "exit"}:
                    return None
                request = choice
            else:
                if search.venues:
                    print("The search did not provide a usable venue URL.")
                request = None
