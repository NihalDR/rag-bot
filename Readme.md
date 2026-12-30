# RAG Bot

A command-line question-answering bot that searches your text and Markdown documents with ChromaDB, then uses Google Gemini to answer questions from the retrieved text.

## Requirements

- Python 3.11 or later
- A Google Gemini API key

## Setup on Windows

Open PowerShell in the project folder:

```powershell
cd "C:\Users\nihal\Desktop\ios\rag-bot"
```

Create a virtual environment and install the dependencies:

```powershell
py -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

Create a `.env` file in the project folder and add your Gemini API key:

```text
GEMINI_API_KEY=your_api_key_here
```

Keep this key private. Do not commit `.env` or share its contents.

## Add documents

Put the documents you want to search in the `docs` folder. The ingestion script reads `.txt` and `.md` files, including files in subfolders.

Do not add passwords, API keys, or other sensitive information: document text is sent to Gemini for embedding.

## Build or refresh the search index

Run this whenever you add or change documents:

```powershell
& ".\.venv\Scripts\python.exe" .\ingest.py
```

This creates the local `chroma_db` index. Ingestion replaces the existing collection, so make sure the `docs` folder contains the documents you want indexed before running it.

## Start chatting

After ingestion succeeds, run:

```powershell
& ".\.venv\Scripts\python.exe" .\chat.py
```

Type a question at the `You:` prompt. Enter `exit` or `quit` to stop.

## Troubleshooting

- **`python.exe` is not recognized:** In PowerShell, use the `&` call operator and a Windows path, as in the commands above. Avoid paths that start with `/c:/`.
- **`Import ... could not be resolved`:** Install requirements using the virtual environment’s Python. In VS Code, select `.venv\Scripts\python.exe` with **Python: Select Interpreter**.
- **`Missing GEMINI_API_KEY in .env`:** Check that `.env` is in the project folder and contains `GEMINI_API_KEY=...`.
- **Collection not found:** Run ingestion successfully before starting the chat. Also check that the `docs` folder contains at least one `.txt` or `.md` file.
- **No documents found:** Add supported files to `docs` and run ingestion again.