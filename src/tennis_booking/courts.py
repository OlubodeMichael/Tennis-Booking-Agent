from langchain_openai import ChatOpenAI


def search_courts(request: str) -> str:
    """Search the live web for tennis courts matching the user's constraints."""
    model = ChatOpenAI(model="gpt-5.4-mini", use_responses_api=True)
    search_model = model.bind_tools(
        [{"type": "web_search"}],
        tool_choice="required",
    )

    response = search_model.invoke([
        (
            "system",
            "Find tennis courts that match the request. Prefer official venue "
            "and booking pages. Include source URLs in the answer and give hourly "
            "rates when published. Report online booking and slot availability "
            "as separate facts. Mark availability as unverified unless a source "
            "shows a specific open slot.",
        ),
        ("human", request),
    ])

    return response.text