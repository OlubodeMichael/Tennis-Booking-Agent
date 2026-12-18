# Tennis Booking Agent

A command-line agent that finds tennis courts and navigates the venue’s booking site in Chrome. It stops at the **reservation form** or points to the **slot or Reserve button** where you can start booking. The browser stays open so you can enter your details and submit the reservation.

## Quick start

You’ll need Python 3.11–3.14, `uv`, Node.js with `npx`, Google Chrome, and an OpenAI API key.

From the project root, install the locked dependencies and create a local environment file.

```bash
uv sync --locked
test -f .env || cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. The default model is `gpt-5.4-mini`. If you change `TENNIS_MODEL`, use an OpenAI model that supports Responses API web search and structured outputs.

### Find a court

```bash
uv run tennis-booking --query "Find indoor tennis courts near Landover, Maryland"
```

Choose a venue by number or refine the search in the terminal. After you confirm the venue, Chrome opens and the terminal shows each decision as the agent navigates. At handoff, continue in Chrome. Press Enter in the terminal when you’re ready to close the browser session.

### Start from a venue page

Replace the example URL with the venue’s website or booking page.

```bash
uv run tennis-booking "Example Tennis Center" "https://example.com/booking" --snapshot
```

| Option | What it does |
| --- | --- |
| `--date YYYY-MM-DD` | Requests a specific court date. |
| `--time HH:MM` | Requests a start time in the venue’s local time. |
| `--snapshot` | Prints the accessibility snapshot of the final page. |

## How it works

```mermaid
flowchart TD
    Search["Search courts through MCP"] --> Confirm["Select and confirm venue"]
    Confirm --> Open["Open venue page"]
    Open --> Read["Read page snapshot"]
    Read --> Decide{"Next action"}
    Decide -->|Search or navigate| Act["Use Playwright MCP"]
    Act --> Read
    Decide -->|Booking step found or access blocked| Handoff["Hand off in Chrome"]
```

1. **Find venues.** A FastMCP server exposes `search_courts`. The LangChain agent calls it and turns web-search results into a list of venues with source or booking links.
2. **Navigate the site.** LangGraph coordinates a loop that reads the current page’s accessibility snapshot, asks the model for the next action, and runs that action through Playwright MCP. When an action opens one new tab, the agent switches to it before taking the next snapshot.
3. **Hand off at booking.** When a public link leads to a blank reservation form, the agent can open it. When choosing a slot or pressing **Reserve** is the next booking action, it leaves you on that page and identifies the control. If sign-in blocks access or the site gives no clear way forward, you can continue from the current page.

The navigation loop stops on a repeated action or after eight browser actions. It reports available times when it can verify them in the page snapshot.

## Project files

| File | Responsibility |
| --- | --- |
| `courts.py` | Searches the web for venues and published booking links. |
| `mcp_server.py` | Exposes the court-search function over MCP. |
| `mcp_client.py` | Checks tool discovery and can call the search tool directly. |
| `agent.py` | Handles venue searches, clarifications, and selection. |
| `workflow.py` | Defines the LangGraph workflow, action checks, and booking handoff. |
| `browser.py` | Manages the Playwright MCP session and tab switching. |

The application modules live in `src/tennis_booking/`.

## Tests

```bash
uv run --locked pytest
```

The suite uses simulated browser responses to cover new tabs, repeated actions, date filters, and handoff at both a form and a Reserve button.

List the tools exposed by the court-search MCP server.

```bash
uv run python -m tennis_booking.mcp_client
```
