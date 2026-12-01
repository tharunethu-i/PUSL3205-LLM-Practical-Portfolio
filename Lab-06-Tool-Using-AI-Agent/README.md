# Lab Sheet 06 – Building a Tool-Using AI Agent

## Project Description
This project demonstrates the development of a tool-using AI agent using Python, LangChain and Ollama. The agent can perform calculations, manage information, retrieve university-related information and interact with Google Calendar.

## Technologies Used
- Python 3.12
- Ollama (Llama 3.2 – 3B)
- LangChain
- SQLite
- ChromaDB
- Google Calendar API

## Project Parts

### Part A – Calculator and Utility Tools
- Calculator
- Date and time
- Notepad
- File search
- File creation
- System information

### Part B – SQLite Memory Agent
- Save information in SQLite
- Retrieve previously stored information
- Perform calculations

### Part C – RAG-Powered Agent
- Retrieve information from university documents
- Answer questions using retrieved context
- Perform calculations and memory searches

### Part D – Google Calendar Integration
- Check today's schedule
- Create Google Calendar events
- Authenticate using Google OAuth 2.0

## Setup Instructions

1. Install Python 3.12 and Ollama.
2. Download the required Ollama model:

   `ollama pull llama3.2:3b`

3. Create and activate a virtual environment.
4. Install dependencies:

   `pip install -r requirements.txt`

5. Configure Google Calendar OAuth credentials locally for Part D.

## Running the Project

Run the relevant Python file:

- Part A: `python calculator_agent.py`
- Part B: `python memory_agent.py`
- Part C and D: `python rag_agent.py`

## Security Note
Google OAuth credentials and tokens are excluded from this repository. Users must configure their own Google Calendar credentials to use Part D.

## Academic Project
PUSL 3205 – Lab Sheet 06