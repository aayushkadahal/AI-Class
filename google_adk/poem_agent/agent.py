
import litellm
import asyncio

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

litellm.suppress_debug_info = True

LLM = LiteLlm(
    model="groq/openai/gpt-oss-20b",
    num_retries=5
)

chat_agent = Agent(
    name="chat_agent",
    model=LLM,
    description="A friendly chat agent",
    instruction="You are a friendly assistant. Answer in one or two short sentences.",
)

APP_NAME = "lucifer"
USER_ID = "aayushka"
SESSION_ID = "456"

# Stores sessions in RAM.
session_service = InMemorySessionService()

# The Runner connects the agent and session service.
runner = Runner(
    agent=chat_agent,
    app_name=APP_NAME,
    session_service=session_service,
)


async def ask(runner, user_id, session_id, query, show_events=False):
    """Send one message to the agent and return its final answer."""

    message = types.Content(
        role="user",
        parts=[types.Part(text=query)]
    )

    final_answer = ""

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=message
    ):

        parts = (
            event.content.parts
            if event.content and event.content.parts
            else []
        )

        if show_events:
            for part in parts:
                if part.function_call:
                    print(f"[event] tool call: {part.function_call.name}")

                elif part.function_response:
                    print(f"[event] tool result: {part.function_response.response}")

                elif part.text and part.thought:
                    print(f"[event] thinking: {part.text[:150]}")

                elif part.text:
                    print(f"[event] text: {part.text[:150]}")

        if event.is_final_response():
            final_answer = "".join(
                p.text for p in parts if p.text and not p.thought
            )

    return final_answer


async def main():

    # Create an empty conversation.
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID
    )

    print("Runner is ready!")

    answer = await ask(
        runner,
        USER_ID,
        SESSION_ID,
        "Write a short poem about learning AI.",
        show_events=True
    )

    print("\nAgent response:")
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
