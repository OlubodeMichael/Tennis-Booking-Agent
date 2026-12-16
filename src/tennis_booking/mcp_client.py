import asyncio
import sys

from fastmcp import Client
from fastmcp.client.transports import StdioTransport


async def main() -> None:
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "tennis_booking.mcp_server"],
    )

    async with Client(transport) as client:
        tools = await client.list_tools()
        print("Available tools:", ", ".join(tool.name for tool in tools))

        result = await client.call_tool(
            "search_courts",
            {
                "request": (
                    "Find indoor tennis courts near ZIP code 20785 "
                    "under $30 per hour. Include source links."
                ),
            },
        )

        if result.data is not None:
            print(result.data)
        else:
            for block in result.content:
                if block.type == "text":
                    print(block.text)


if __name__ == "__main__":
    asyncio.run(main())