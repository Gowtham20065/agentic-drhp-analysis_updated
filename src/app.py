from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in sys.path when invoked via chainlit CLI
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chainlit as cl
from langchain_core.messages import AIMessage, HumanMessage

from src.agent import build_agent


@cl.on_chat_start
async def start() -> None:
    cl.user_session.set("agent", build_agent())
    cl.user_session.set("chat_history", [])
    await cl.Message(
        content="**DRHP Financial Analyst Ready.**\n\n"
        "Ask about filing metrics, risk factors, or financial calculations "
        "(e.g., *'Calculate revenue growth from FY22 to FY24 and cite the source pages'*)."
    ).send()


@cl.on_message
async def answer(message: cl.Message) -> None:
    agent = cl.user_session.get("agent")
    history = cl.user_session.get("chat_history", [])

    user_msg = HumanMessage(content=message.content)
    history.append(user_msg)

    reply = cl.Message(content="")
    await reply.send()

    try:
        final = ""
        async for event in agent.astream({"messages": history}):
            for node, update in event.items():
                if node == "tools":
                    for tool_msg in update.get("messages", []):
                        async with cl.Step(name="Tool Execution", type="tool") as step:
                            step.output = str(tool_msg.content)[:1000]
                elif node == "agent":
                    for output in update.get("messages", []):
                        if isinstance(output, AIMessage) and not output.tool_calls:
                            final = str(output.content)

        if final:
            await reply.stream_token(final)
            history.append(AIMessage(content=final))
            cl.user_session.set("chat_history", history)
        else:
            reply.content = "No response generated."
        await reply.update()
    except Exception as exc:
        reply.content = f"Unable to answer: {exc}"
        await reply.update()
