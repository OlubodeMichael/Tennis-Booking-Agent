import asyncio
import os
import sys
from argparse import ArgumentParser

from dotenv import load_dotenv
from fastmcp import Client
from fastmcp.client.transports import StdioTransport


def court_search_client() -> Client:
    env = {
        name: os.environ[name]
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "TENNIS_MODEL")
        if name in os.environ
    }
    return Client(
        StdioTransport(
            command=sys.executable,
            args=["-m", "tennis_booking.mcp_server"],
            env=env,
            keep_alive=False,
        ),
        mode="legacy",
        init_timeout=30,
        timeout=90,
    )


async def check_search(request: str | None) -> None:
    async with court_search_client() as client:
        tools = await client.list_tools()
        print("Tools:", ", ".join(tool.name for tool in tools))
        if request:
            result = await client.call_tool("search_courts", {"request": request})
            if isinstance(result.data, str):
                print(result.data)
            else:
                for block in result.content:
                    if block.type == "text":
                        print(block.text)


if __name__ == "__main__":
    load_dotenv()
    parser = ArgumentParser(description="Test court discovery directly through MCP.")
    parser.add_argument("request", nargs="?", help="Search query. Omit to list tools only.")
    asyncio.run(check_search(parser.parse_args().request))
