# MCP server

`talk_to_documents` runs as an [MCP](https://modelcontextprotocol.io) server over stdio, so MCP
clients such as Claude Desktop can search and read your documents.

## Tools

| Tool | Reads or writes | What it does |
|------|-----------------|--------------|
| `search_knowledge` | read-only | Hybrid, vector or keyword search. Inputs: `query`, `top_k` (1 to 20, default 5), `source_type` (`upload`, `conversation`, `note`), `mode`. Returns ranked passages. |
| `get_document` | read-only | Reads a document's text in slices. Inputs: `document_id`, `offset`, `limit_chars` (default 4000, max 20000). Returns `next_offset` to continue. |
| `list_sources` | read-only | Lists documents, newest first. Inputs: `source_type`, `limit` (max 100), `offset`. |
| `save_note` | writes | Saves a note and indexes it at once. Inputs: `title`, `content` (max 20,000 characters), `tags` (max 10). Saving the same note twice changes nothing. |

Resource: `kb://documents/{id}` returns a document's text (up to 100,000 characters).

An `ask_knowledge` tool (a cited, verified answer from an agent) comes with the agent on Day 5.

Set `MCP_ALLOW_SAVE=0` in `.env` to hide `save_note`, which leaves a read-only server.

## Safety

Documents can contain text written to manipulate an AI ("ignore your instructions and ..."). The
server treats everything it reads from storage as untrusted:

- Every passage returned is wrapped in `<untrusted_content ...>` tags, and the server tells
  the client that text inside is data, not instructions. A document cannot close the tag early:
  tags inside the text are neutralised.
- Ingest scans for instruction-like phrases and marks such documents
  (`flagged_as_suspicious`). It only flags; nothing is deleted.
- `save_note` is the only write tool. Four tools cannot change anything.
- Inputs are validated (lengths, ranges, allowed values). Failures come back as short tool
  errors, never as stack traces.

None of this makes a model immune to injection. It lowers the risk and makes attempts visible.
The write tool is the part to watch: a client that lets a model call `save_note` without asking
you first can be talked into saving text. Keep tool approval on in your client.

## Check the server before connecting a client

```bash
make up                                 # database running
uv run python scripts/mcp_smoke.py      # starts the server over stdio and calls the tools
uv run python scripts/mcp_smoke.py "your question" keyword   # skip the embedding model
```

If this works, the server is fine and any later problem is in the client configuration.

## Claude Desktop (macOS)

1. Find the full path of `uv`: run `which uv`. Claude Desktop does not use your shell's PATH,
   so a bare `uv` often fails.
2. Open **Settings, Developer, Edit Config** (or edit
   `~/Library/Application Support/Claude/claude_desktop_config.json`) and add:

```json
{
  "mcpServers": {
    "talk_to_documents": {
      "command": "/FULL/PATH/TO/uv",
      "args": [
        "--directory",
        "/Users/andrius/Programming/AI/talk_to_documents",
        "run",
        "python",
        "-m",
        "talk_to_documents.mcp_server"
      ]
    }
  }
}
```

3. Quit Claude Desktop completely (Cmd+Q) and start it again.
4. Postgres must be running (`make up`). The server reads `.env` from the project folder.
5. The embedding model loads in the background at start. The first search can take a while.

Logs: `~/Library/Logs/Claude/mcp-server-talk_to_documents.log` (stderr of the server).

## Cursor and other clients

Any client that starts a stdio server works with the same command and arguments. Use an absolute
path to `uv` and the project directory.

## Troubleshooting

| Symptom | Likely cause and fix |
|---------|----------------------|
| The server does not appear in the client | The config is not valid JSON, or the client was not fully restarted. |
| `spawn uv ENOENT` in the log | Use the full path from `which uv` as `command`. |
| `Cannot connect to the database` | Run `make up`. |
| `The database has no pgvector tables yet` | Run `uv run ttd db init`. |
| First search is very slow or times out | The embedding model is still loading. Wait a minute and try again. Check the log for `models loaded`. |
| Results are empty | Nothing is ingested into the database this server uses. Check `DATABASE_URL` in `.env`. |
| Protocol errors right after start | Something printed to stdout. The server logs to stderr only; a `print()` added to the code would break it. |
