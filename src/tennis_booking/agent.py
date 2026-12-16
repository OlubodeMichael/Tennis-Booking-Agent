import asyncio
import sys
from dotenv import load_dotenv

from fastmcp.client.transports import StdioTransport
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI


async def main() -> None:
    load_dotenv()

    model = ChatOpenAI(model="gpt-5.4-mini", use_responses_api=True)
    adapter = MCPAdapter(
        StdioTransport(
            command=sys.executable,
            args=["-m", "tennis_booking.mcp_server"],
        )
    )
    tools = await adapter.list_tools()
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=(
            "You help users find tennis courts. "
            "Ask for a city or ZIP code if the conversation has no location. "
            "Once you have a location, use search_courts to look up venues. "
            "Carry forward the user's previous constraints unless they change them. "
            "Include source links. Report an open slot only when the source "
            "shows that specific date and time as available."
        ),
    )

    messages: list[BaseMessage] = []

    while True:
        request = input("You (type 'exit' to quit): ").strip()

        if request.lower() == "exit":
            break
        if not request:
            continue

        messages.append(HumanMessage(content=request))
        previous_count = len(messages)
        result = await agent.ainvoke({"messages": messages})
        messages = result["messages"]

        # Print only the tool calls made on this turn.
        for message in messages[previous_count:]:
            for call in getattr(message, "tool_calls", []):
                print(f"Tool: {call['name']} | Arguments: {call['args']}")

        print(f"Agent: {messages[-1].text}\n")


if __name__ == "__main__":
    asyncio.run(main())