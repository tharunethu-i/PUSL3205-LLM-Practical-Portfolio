
import sqlite3
import ast
import operator

from datetime import datetime
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

# ==========================================
# 1. SQLITE DATABASE
# ==========================================

DATABASE_NAME = "agent_memory.db"


def initialize_database():
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            memory TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


def save_memory(memory):
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute(
        "INSERT INTO memories (memory, created_at) VALUES (?, ?)",
        (memory, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )

    connection.commit()
    connection.close()

    return "Memory saved successfully!"


def search_memory(keyword):
    connection = sqlite3.connect(DATABASE_NAME)
    cursor = connection.cursor()

    cursor.execute(
        "SELECT memory FROM memories WHERE memory LIKE ?",
        (f"%{keyword}%",)
    )

    results = cursor.fetchall()
    connection.close()

    if not results:
        return "No matching memories found."

    return "\n".join(row[0] for row in results)


# ==========================================
# 2. CALCULATOR TOOL
# ==========================================

operations = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod
}


def safe_calculate(expression):
    tree = ast.parse(expression, mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](
                evaluate(node.left),
                evaluate(node.right)
            )

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value

        raise ValueError("Unsupported mathematical expression")

    return evaluate(tree)


@tool
def calculator(expression: str) -> str:
    """Calculate mathematical expressions such as 25 * 4."""
    try:
        return str(safe_calculate(expression))
    except Exception as error:
        return f"Calculation error: {error}"


# ==========================================
# 3. MEMORY SEARCH TOOL
# ==========================================

@tool
def memory_search(action: str, content: str) -> str:
    """
    Manage stored memories.
    Use action='save' to remember new information.
    Use action='search' to find previously stored information.
    The content parameter contains the information or search keyword.
    """
    if action.lower() == "save":
        return save_memory(content)

    elif action.lower() == "search":
        return search_memory(content)

    return "Invalid action. Use save or search."


# ==========================================
# 4. INITIALIZE AI MODEL
# ==========================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

tools = [calculator, memory_search]

llm_with_tools = llm.bind_tools(tools)

tool_map = {item.name: item for item in tools}


# ==========================================
# 5. AGENT EXECUTION LOOP
# ==========================================



def run_agent(user_input):

    normalized = user_input.lower().strip()

    # Handle common memory-recall questions reliably
    if (
        "what is my name" in normalized
        or "what's my name" in normalized
        or "who am i" in normalized
    ):
        print("\nAgent is searching its memory...")

        print("\nTool selected: memory_search")
        tool_args = {"action": "search", "content": "name"}
        print("Tool input:", tool_args)

        result = memory_search.invoke(tool_args)

        print("Tool result:", result)
        print("\nAgent:", result)
        return

    messages = [
        HumanMessage(
            content=(
                "You are an AI assistant with persistent SQLite memory. "
                "When the user asks you to remember something, save the "
                "COMPLETE FACT as a meaningful sentence, not just the answer. "
                "For example, if the user says 'Remember that my favourite "
                "programming language is Python', save exactly "
                "'My favourite programming language is Python'. "
                "Use memory_search with action='search' when the user asks "
                "to recall information. Search using meaningful keywords. "
                "Use calculator for calculations. Never invent memories. "
                "Use action='search' when the user asks to recall information. "
                "Use calculator for calculations. "
                "Never invent memories.\n"
                "User request: " + user_input
            )
        )
    ]

    print("\nAgent is processing your request...")

    for step in range(5):

        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            print("\nAgent:", response.content)
            return

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            print("\nTool selected:", tool_name)
            print("Tool input:", tool_args)

            result = tool_map[tool_name].invoke(tool_args)

            print("Tool result:", result)

            if tool_name == "memory_search":
                print("\nAgent:", result)
                return

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"]
                )
            )

    print("Maximum tool execution steps reached.")




# ==========================================
# 6. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    initialize_database()

    print("===== AI AGENT WITH SQLITE MEMORY =====")
    print("Type 'exit' to stop the agent.")

    while True:

        user_input = input("\nYou: ")

        if user_input.lower() == "exit":
            print("Agent stopped.")
            break

        run_agent(user_input)
