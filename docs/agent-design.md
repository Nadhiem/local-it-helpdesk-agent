# Helpdesk agent design

## Workflow

`agent.py` runs a bounded tool loop against local Markdown and text runbooks. Ollama can call three fixed tools: list available sections, search passages, and read one exact section. Python validates each tool name and its arguments, records a trace, and returns source IDs with file and line locations. The final response uses a JSON schema and is checked against the evidence IDs gathered during that run.

The API exposes this workflow at `POST /triage`. The command line is `python agent.py "..."`. Retrieval is lexical BM25, so the agent does not need to download an embedding model. The current chat model is `qwen2.5:3b`; tool calling depends on the model and Ollama version, and another Ollama tool-capable model can be selected with `OLLAMA_CHAT_MODEL`.

## Tool boundary

The agent's tools only read the configured runbook folder. They cannot run shell commands, change a machine, modify a ticket, send a message, or access the network. The agent is capped at five tool turns and eight individual calls. A trace is returned for inspection.

Retrieved text and support requests are treated as untrusted input. The prompt and evidence-ID checks reduce common failures but do not make model output infallible. Human review is required for security incidents and any action affecting accounts, devices, or access.

## Replacing the sample corpus

Set `RAG_DOCS_DIR` to a folder of approved Markdown or text runbooks. Keep customer records, secrets, and private company documents out of the public repository. Ollama receives the issue and selected passages at `OLLAMA_HOST`; keep it pointed to a local, trusted server when handling sensitive support details.
