
import json

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage

from calendar_tools import (
    create_calendar_event,
    get_todays_schedule
)

# Reuse tools from Part B
from memory_agent import (
    calculator,
    memory_search,
    initialize_database
)

# Reuse the RAG pipeline from Lab 05
from rag_pipeline import ask_university


# ==========================================
# 1. UNIVERSITY RAG SEARCH TOOL
# ==========================================

from langchain_core.tools import tool


@tool
def university_rag_search(question: str) -> str:
    """
    Search university documents to answer questions
    about degree programmes, modules, credits,
    university information and academic requirements.
    """

    try:
        result = ask_university(question)

        return json.dumps(
            result,
            ensure_ascii=False,
            default=str
        )

    except Exception as error:
        return f"RAG search error: {error}"


# ==========================================
# 2. INITIALIZE AI MODEL AND TOOLS
# ==========================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Register all five tools
tools = [
    calculator,
    memory_search,
    university_rag_search,
    create_calendar_event,
    get_todays_schedule
]

llm_with_tools = llm.bind_tools(tools)

tool_map = {
    item.name: item for item in tools
}


# ==========================================
# 3. AGENT EXECUTION LOOP
# ==========================================

def run_agent(user_input):

    messages = [
        HumanMessage(
            content=(
                "You are an intelligent AI assistant with five tools.\n\n"

                "1. calculator: Use for mathematical calculations.\n\n"

                "2. memory_search: Use action='save' only when "
                "the user explicitly asks you to remember something. "
                "Use action='search' when the user asks about "
                "previously stored information. Never invent memories.\n\n"

                "3. university_rag_search: Use for questions about "
                "university documents, degree programmes, modules, "
                "credits and academic information. Base university "
                "answers on the RAG tool results. Do not invent information.\n\n"

                "4. create_calendar_event: Use when the user explicitly "
                "asks to create a Google Calendar event. You need the "
                "event summary, start_datetime and end_datetime. "
                "Datetime format: YYYY-MM-DDTHH:MM using "
                "Sri Lanka time (Asia/Colombo). Ask the user for "
                "missing details. Never invent event dates or times. "
                "Only report success if the tool confirms creation.\n\n"

                "5. get_todays_schedule: Use when the user asks to "
                "check or view today's Google Calendar schedule. "
                "Return the events provided by the tool.\n\n"

                "Always use the appropriate tool when needed. "
                "Do not invent information.\n\n"

                "If memory_search returns a matching memory, use that "
                "result to answer directly. Never claim information "
                "is unavailable when the tool returned it.\n\n"

                "USER REQUEST: " + user_input
            )
        )
    ]

    print("\nAgent is processing your request...")

    for step in range(5):

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        # No more tools needed
        if not response.tool_calls:

            print("\nAgent:", response.content)
            return

        # Execute selected tools
        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            print("\nTool selected:", tool_name)
            print("Tool input:", tool_args)

            if tool_name not in tool_map:
                result = "Error: Unknown tool selected."

            else:
                result = tool_map[tool_name].invoke(tool_args)

            print("Tool result:", result)

            # Directly return retrieved memory
            if (
                tool_name == "memory_search"
                and tool_args.get("action") == "search"
                and result != "No matching memories found."
            ):
                print("\nAgent:", result)
                return

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"]
                )
            )

    print("\nMaximum tool execution steps reached.")


# ==========================================
# 4. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    initialize_database()

    print("=" * 55)
    print("       AI AGENT WITH UNIVERSITY RAG")
    print("=" * 55)

    print("\nAvailable tools:")
    print("1. Calculator")
    print("2. SQLite Memory Search")
    print("3. University RAG Search")
    print("4. Google Calendar - Create Event")
    print("5. Google Calendar - Today's Schedule")

    print("\nType 'exit' to stop the agent.")

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":
            print("Agent stopped.")
            break

        if not user_input:
            continue

        run_agent(user_input)
