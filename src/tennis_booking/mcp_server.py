from dotenv import load_dotenv
from fastmcp import FastMCP

from tennis_booking.courts import search_courts as run_court_search

mcp = FastMCP("Tennis Court Search")


@mcp.tool
def search_courts(request: str) -> str:
    """Search for tennis courts by location, court type, and budget."""
    return run_court_search(request)


if __name__ == "__main__":
    load_dotenv()
    mcp.run(transport="stdio")