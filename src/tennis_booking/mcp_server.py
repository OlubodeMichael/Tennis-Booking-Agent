from dotenv import load_dotenv
from fastmcp import FastMCP

from tennis_booking.courts import search_courts

mcp = FastMCP("Tennis Court Search")
mcp.tool(search_courts)


if __name__ == "__main__":
    load_dotenv()
    mcp.run(transport="stdio", show_banner=False)
