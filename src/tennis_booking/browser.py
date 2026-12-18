import re
import shutil
from dataclasses import dataclass
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

PLAYWRIGHT_PACKAGE = "@playwright/mcp@0.0.88"

TAB_LINE = re.compile(
    r"^\s*- (?P<index>\d+): (?:(?P<current>\(current\)) )?"
    r"\[.*\]\((?P<url>.*)\)\s*$",
    re.MULTILINE,
)


class BrowserNavigationError(RuntimeError):
    """The browser needs the user to continue."""


@dataclass(frozen=True)
class BrowserTab:
    index: int
    url: str
    current: bool


def parse_tabs(text: str) -> list[BrowserTab]:
    return [
        BrowserTab(int(match["index"]), match["url"], bool(match["current"]))
        for match in TAB_LINE.finditer(text)
    ]


def playwright_client() -> Client:
    npx = shutil.which("npx")
    if npx is None:
        raise RuntimeError("Install Node.js with npx, then run the workflow again.")

    return Client(
        StdioTransport(
            command=npx,
            args=["-y", "--prefer-offline", PLAYWRIGHT_PACKAGE, "--isolated"],
            keep_alive=False,
        ),
        mode="legacy",
        init_timeout=90,
        timeout=75,
    )


class BookingBrowser:
    def __init__(self, client: Client):
        self.client = client

    async def text(self, tool: str, arguments: dict[str, Any]) -> str:
        result = await self.client.call_tool(tool, arguments)
        return "\n".join(block.text for block in result.content if block.type == "text")

    async def snapshot(self) -> tuple[str, str]:
        result = await self.text("browser_snapshot", {})
        url_match = re.search(r"^- Page URL: (\S+)", result, re.MULTILINE)
        if url_match:
            url = url_match[1]
        else:
            tabs = parse_tabs(result)
            url = next((tab.url for tab in tabs if tab.current), "")
        # Browser MCP surrounds the accessibility tree with diagnostic sections.
        # Send only the tree to the model and the repeat-action check.
        snapshot_match = re.search(
            r"### Snapshot[^\n]*\s*```(?:yaml|yml)?\n(.*?)\n```",
            result,
            re.DOTALL,
        )
        return url, snapshot_match[1] if snapshot_match else result

    async def tabs(self) -> list[BrowserTab]:
        return parse_tabs(await self.text("browser_tabs", {"action": "list"}))

    async def perform(self, tool: str, arguments: dict[str, Any]) -> None:
        before = {tab.index for tab in await self.tabs()}
        await self.text(tool, arguments)
        after = await self.tabs()
        new_tabs = [tab for tab in after if tab.index not in before]

        if len(new_tabs) > 1:
            raise BrowserNavigationError("The page opened several tabs. Continue in the browser.")
        if new_tabs and not new_tabs[0].current:
            await self.text("browser_tabs", {"action": "select", "index": new_tabs[0].index})
