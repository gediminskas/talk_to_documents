"""Start the MCP server as a subprocess (the way Claude Desktop does) and call its tools.

Run: uv run python scripts/mcp_smoke.py ["your query" [hybrid|vector|keyword]]

It lists the tools, lists your documents, and runs one search. Use it before you configure
Claude Desktop: if this works, the server is fine and any remaining problem is in the client
configuration. The first search loads the embedding model, which can take a while.
"""

import asyncio
import json
import os
import sys

from mcp.client import Client
from mcp.client.stdio import StdioServerParameters


async def main(query: str, mode: str) -> int:
    params = StdioServerParameters(
        command=sys.executable, args=['-m', 'talk_to_documents.mcp_server'], env=dict(os.environ)
    )
    async with Client(params, read_timeout_seconds=300) as client:
        tools = (await client.list_tools()).tools
        print('tools:')
        for tool in tools:
            kind = 'read-only' if tool.annotations and tool.annotations.read_only_hint else 'writes'
            print(f'  {tool.name:18} {kind}')

        listing = await client.call_tool('list_sources', {'limit': 5})
        if listing.is_error:
            print('list_sources failed:', listing.content[0].text)
            return 1
        data = listing.structured_content
        print(f'\n{data["total"]} document(s); newest:')
        for doc in data['documents']:
            flag = '  [suspicious]' if doc['flagged_as_suspicious'] else ''
            print(f'  {doc["document_id"][:8]}  {doc["title"]}{flag}')

        print(f'\nsearching for: {query!r} ({mode})')
        found = await client.call_tool(
            'search_knowledge', {'query': query, 'top_k': 3, 'mode': mode}
        )
        if found.is_error:
            print('search_knowledge failed:', found.content[0].text)
            return 1
        for hit in found.structured_content['hits']:
            body = ' '.join(hit['text'].split())[:160]
            print(f'  {hit["rank"]}. {hit["title"]} (score {hit["score"]})\n     {body}')
        print('\nraw structure of the first hit:')
        if found.structured_content['hits']:
            print(
                json.dumps(found.structured_content['hits'][0], indent=2, ensure_ascii=False)[:600]
            )
    return 0


if __name__ == '__main__':
    query = sys.argv[1] if len(sys.argv) > 1 else 'test'
    mode = sys.argv[2] if len(sys.argv) > 2 else 'hybrid'
    sys.exit(asyncio.run(main(query, mode)))
