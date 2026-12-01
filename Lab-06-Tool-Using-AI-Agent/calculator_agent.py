
import platform
import psutil
import os
import subprocess
import tempfile
import sys
import ast
import operator
from pathlib import Path
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from datetime import datetime


# Project folder
PROJECT_DIR = Path(__file__).resolve().parent


# Safely supported mathematical operations
operators = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate_expression(expression):

    """Evaluate a mathematical expression safely."""

    def evaluate(node):

        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](
                evaluate(node.left),
                evaluate(node.right)
            )

        if isinstance(node, ast.UnaryOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.operand))

        raise ValueError("Unsupported mathematical expression.")

    tree = ast.parse(expression, mode="eval")
    return evaluate(tree.body)


@tool
def calculator(expression: str) -> str:
    """Calculate mathematical expressions."""

    try:
        result = calculate_expression(expression)
        return f"The answer is {result}"

    except Exception as error:
        return f"Calculation error: {error}"


@tool
def get_current_datetime() -> str:
    """Get the current date and time."""

    return datetime.now().strftime(
        "%A, %d %B %Y, %I:%M:%S %p"
    )


@tool
def open_notepad_and_write(text: str) -> str:
    """Open Windows Notepad and write the supplied text."""

    try:
        file_path = Path(tempfile.gettempdir()) / "agent_notepad.txt"
        file_path.write_text(text, encoding="utf-8")

        subprocess.Popen(["notepad.exe", str(file_path)])

        return f"Notepad opened with the following text: {text}"

    except Exception as error:
        return f"Error opening Notepad: {error}"


@tool
def search_files(directory: str, extension: str) -> str:
    """Search for files with a specified extension in a directory."""

    try:
        path = Path(directory)

        if not path.is_absolute():
            path = PROJECT_DIR / path

        if not path.is_dir():
            return f"Directory not found: {path}"

        extension = extension.lower()

        if not extension.startswith("."):
            extension = "." + extension

        matching_files = []

        for root, dirs, files in os.walk(path):

            dirs[:] = [
                d for d in dirs
                if d not in {"rag_agent_env", "rag_agent_env_clean", ".git", "__pycache__"}
            ]

            for filename in files:

                if filename.lower().endswith(extension):
                    matching_files.append(
                        os.path.join(root, filename)
                    )

        if not matching_files:
            return f"No {extension} files found in {path}"

        return "\n".join(matching_files)

    except Exception as error:
        return f"File search error: {error}"


@tool
def create_text_file(file_path: str, content: str) -> str:
    """Create a text file in the project folder or at a specified path."""

    try:
        path = Path(file_path)

        if not path.is_absolute():
            path = PROJECT_DIR / path

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

        return f"File created successfully: {path}"

    except Exception as error:
        return f"File creation error: {error}"


@tool
def get_system_information() -> str:
    """Display operating system, processor, RAM and Python version."""

    try:
        system = platform.system()
        version = platform.version()
        processor = platform.processor()
        python_version = sys.version

        memory = psutil.virtual_memory()

        total_memory = memory.total / (1024 ** 3)
        available_memory = memory.available / (1024 ** 3)

        information = f"""
COMPUTER SYSTEM INFORMATION

Operating System: {system}
OS Version: {version}
Processor: {processor}
Python Version: {python_version}
Total RAM: {total_memory:.2f} GB
Available RAM: {available_memory:.2f} GB
"""

        return information

    except Exception as error:
        return f"System information error: {error}"


# Initialize Ollama language model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# Register all six tools
tools = [
    calculator,
    get_current_datetime,
    open_notepad_and_write,
    search_files,
    create_text_file,
    get_system_information
]

tools_by_name = {
    item.name: item for item in tools
}

llm_with_tools = llm.bind_tools(tools)


# Agent execution loop
def run_agent(user_query):

    instructions = """
You are a helpful AI assistant with six tools.

Choose the correct tool based on the user's request.

1. calculator:
Use for mathematical calculations.

2. get_current_datetime:
Use when the user asks for the current date or time.

3. open_notepad_and_write:
Use only when the user asks to open Notepad and write or display a note.

4. search_files:
Use when the user asks to search for files.
For searches in the current project, use directory='.'
Use the requested file extension.
Never invent directory paths.

5. create_text_file:
Use when the user asks to create or save a file.
Always use the requested filename and content.
For files in the current project, use only the filename,
for example test_output.txt.
Do not use the Notepad tool for file creation.

6. get_system_information:
Use when the user asks about their computer or system.
Include the Python version in your answer.

Always use the appropriate tool.
Do not invent tool results.
"""

    messages = [
        HumanMessage(
            content=instructions + "\nUSER REQUEST: " + user_query
        )
    ]

    print("\nAgent is processing your request...\n")

    for step in range(5):

        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            print("Agent:", response.content)
            return

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            print(f"Tool selected: {tool_name}")
            print(f"Tool input: {tool_args}")

            selected_tool = tools_by_name[tool_name]
            tool_result = selected_tool.invoke(tool_args)

            print("Tool result:", tool_result)

            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )

    print("Agent stopped: maximum tool steps reached.")


# Main program
if __name__ == "__main__":

    print("=" * 45)
    print("       CALCULATOR AI AGENT")
    print("=" * 45)

    print("\nAvailable tools:")

    for item in tools:
        print("-", item.name)

    while True:

        query = input(
            "\nEnter your question (or type 'exit' to stop): "
        )

        if query.lower() == "exit":
            print("Agent stopped.")
            break

        if not query.strip():
            continue

        run_agent(query)
