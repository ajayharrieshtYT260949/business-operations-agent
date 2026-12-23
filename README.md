# Business Operations AI Agent

An AI-powered business operations agent built with Python, FastAPI, PostgreSQL, and a locally running Large Language Model (LLM).

This project demonstrates how an AI agent can understand business-related goals, select appropriate tools, execute operations, retrieve information, apply security guardrails, and request human approval before performing protected actions.

## Project Overview

Traditional chatbots primarily generate responses to user prompts. An AI agent goes further by coordinating tools and executing actions to achieve a requested goal.

This project implements a controlled AI agent that can:

- Understand user requests.
- Identify the appropriate tools.
- Retrieve business information from a database and knowledge base.
- Perform calculations.
- Draft email communications.
- Enforce security guardrails.
- Request human approval for protected operations.
- Maintain execution history and audit records.
- Control token usage and execution limits.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Language Model | Qwen2.5 1.5B |
| Local Model Runtime | Ollama |
| Database | PostgreSQL |
| API Communication | HTTP / REST |
| Testing | Pytest |
| Version Control | Git and GitHub |

## Project Architecture

```text
                 User
                  |
                  v
          Frontend Interface
             HTML/CSS/JS
                  |
                  | HTTP Requests
                  v
               FastAPI
                  |
                  v
              AI Agent
                  |
          Local LLM - Ollama
             Qwen2.5 1.5B
                  |
                  v
          Tool Selection
                  |
       +----------+----------+
       |          |          |
       v          v          v
    Sales       Knowledge   Calculator
    Query        Search
       |
       v
   PostgreSQL

       Agent also supports
       Email Drafting
       Human Approval
       Security Guardrails
       Audit Logging
       Cost Controls
```

## Task 1 — Agent Core and Memory

**Objective:** Build the core AI agent and establish its ability to understand business requests and use tools.

### Implemented functionality

- Agent core and execution workflow.
- Tool selection and execution.
- Business sales database queries.
- Knowledge base retrieval.
- Mathematical calculations.
- Email drafting.
- Agent memory and execution state management.

### Available tools

1. `query_sales` — Retrieves sales information from the database.
2. `search_kb` — Searches the company knowledge base.
3. `calculate` — Performs mathematical calculations.
4. `draft_email` — Creates email drafts and supports simulated sending.

## Task 2 — AI Agent Guardrails

**Objective:** Implement security mechanisms to prevent unsafe or inappropriate agent behaviour.

### Implemented functionality

- Input validation.
- Prompt injection detection.
- Output validation.
- Personally Identifiable Information (PII) detection and protection.
- Untrusted tool output handling.
- Security event logging.

The guardrails validate requests and responses to help ensure that the agent operates within defined security boundaries.

## Task 3 — Human Approval, Audit Logging and Cost Controls

**Objective:** Introduce controlled execution for sensitive operations and monitor agent resource usage.

### Implemented functionality

- Risk classification of agent actions.
- READ, WRITE, and SEND_DELETE permission categories.
- Human approval workflow for protected operations.
- Pending approval management.
- Approval and rejection endpoints.
- Agent execution pause and resume.
- Audit logging of agent actions.
- Execution history and run inspection.
- Token budget per run.
- Maximum five runs per user per hour.
- Maximum agent iteration limit.

Protected operations require human approval before execution. The email sending functionality is simulated and does not send external emails.

## Task 4 — Demo and Presentation

**Objective:** Demonstrate the completed AI agent through a web-based interface.

### Implemented functionality

- Web-based demo interface.
- User goal submission.
- Agent execution status.
- Execution step display.
- Pending human approval visibility.
- Approve and reject actions.
- Backend integration through FastAPI endpoints.

The demo interface allows users to interact with the agent and observe its execution and approval workflow.

### Demonstration scenarios

1. Calculate business revenue using the calculation tool.
2. Retrieve company reporting policies using the knowledge base.
3. Retrieve monthly sales revenue from PostgreSQL.
4. Create an email draft.
5. Demonstrate human approval for a protected email operation.
6. Demonstrate prompt injection detection and blocking.

## Running the Project Locally

### Prerequisites

- Python installed.
- PostgreSQL installed and running.
- Ollama installed and running.
- Qwen2.5 1.5B model available locally.

### 1. Clone the repository

```powershell
git clone https://github.com/ajayharrieshtYT260949/business-operations-agent.git
cd business-operations-agent
```

### 2. Create a virtual environment

```powershell
py -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

Configure the database connection, Ollama URL, model name, and other required application settings.

Do not commit the `.env` file or expose database credentials.

### 5. Start Ollama

Ensure the configured model is available:

```powershell
ollama pull qwen2.5:1.5b
```

### 6. Start the FastAPI application

```powershell
uvicorn src.app:app --reload
```

### 7. Access the application

**Demo Interface:**

http://127.0.0.1:8000/demo

**FastAPI API Documentation:**

http://127.0.0.1:8000/docs

## Testing

Run the automated tests using:

```powershell
pytest
```

## Key Learning Outcomes

Through this project, the following concepts were implemented and explored:

- AI agent architecture and tool orchestration.
- Local LLM integration using Ollama.
- FastAPI backend development.
- HTTP-based frontend and backend communication.
- Database integration.
- Knowledge retrieval.
- Input and output security validation.
- Human-in-the-loop approval.
- Audit logging and execution tracking.
- Token budgets and execution limits.

## Conclusion

This project demonstrates the development of a controlled business operations AI agent that combines language model capabilities with practical business tools.

Rather than simply generating text, the agent can coordinate tools, retrieve information, perform calculations, and handle protected operations through human approval and security controls.

The overall objective is to build an AI agent that can perform useful business tasks while maintaining security, accountability, and controlled resource usage.

---

**Project Repository:** [business-operations-agent](https://github.com/ajayharrieshtYT260949/business-operations-agent)

**Developer:** Ajay Harriesh T.