import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq

load_dotenv()


async def main():
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing; add it to your environment or .env file.")

    client = MultiServerMCPClient(
        {
            "math": {
                "command": sys.executable,
                "args": [str(Path(__file__).with_name("mathserver.py"))],
                "transport": "stdio",
            }
        }
    )

    tools = await client.get_tools()
    model = ChatGroq(model="openai/gpt-oss-120b")
    agent = create_agent(model=model, tools=tools)

    math_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "what is (3 + 5) x 12?"}]}
    )

    print("Math response:", math_response["messages"][-1].content)

asyncio.run(main())