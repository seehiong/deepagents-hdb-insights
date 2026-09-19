import asyncio
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage
from autonomous_hdb_deepagents.agent.deep_agent import deep_agent

def extract_final_message(result) -> Optional[str]:
    msgs = result.get("messages")
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, AIMessage):
                # AIMessage.content is typed str | list[str | dict] to allow
                # multimodal responses; a chat completion here is always
                # plain text, but this keeps a genuinely list-shaped
                # response from propagating as something other than str.
                content = m.content
                return content if isinstance(content, str) else str(content)
    return None

async def run_cli(query: str) -> str:
    result = await deep_agent.ainvoke({
        "messages": [HumanMessage(content=query)]
    })
    return extract_final_message(result) or "No output extracted."

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: uv run agent/cli.py \"your query\"")
        raise SystemExit

    query = sys.argv[1]

    async def main():
        output = await run_cli(query)
        print("\n=== FINAL RESPONSE ===\n")
        print(output)

    asyncio.run(main())
