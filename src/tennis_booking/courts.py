import os

from langchain_openai import ChatOpenAI


def make_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("TENNIS_MODEL", "gpt-5.4-mini"),
        use_responses_api=True,
        timeout=60,
        max_retries=1,
    )


def search_courts(request: str) -> str:
    """Search the live web for tennis courts matching a location and preferences."""
    search = make_model().bind_tools(
        [{"type": "web_search"}],
        tool_choice="required",
    )
    response = search.invoke([
        (
            "system",
            "Find up to five real tennis venues matching the request. Prefer official "
            "facility pages. Include each court's name, location, official source URL, "
            "and a direct booking URL only if found. Distinguish published price from "
            "unknown price. A booking link or published schedule alone does not "
            "establish live availability. Use exact published URLs.",
        ),
        ("human", request),
    ])

    urls = dict.fromkeys(
        annotation["url"]
        for block in response.content_blocks
        if block["type"] == "text"
        for annotation in block.get("annotations", [])
        if annotation.get("type") == "citation" and annotation.get("url")
    )
    if urls:
        return response.text + "\n\nCited pages:\n" + "\n".join(urls)
    return response.text
