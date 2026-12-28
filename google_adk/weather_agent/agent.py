
import litellm
import asyncio
import requests
from dotenv import load_dotenv

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

load_dotenv()

litellm.suppress_debug_info = True


def get_weather(lat, lng):
    """Get weather data for the given latitude and longitude using Open-Meteo API."""

    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lng}"
            f"&current_weather=true"
            f"&hourly=temperature_2m,apparent_temperature,relative_humidity_2m,windspeed_10m,rain"
        )

        response = requests.get(url)
        response.raise_for_status()
        data = response.json()

        current_weather = data.get("current_weather", {})
        hourly_data = data.get("hourly", {})

        if not current_weather:
            return {"error": "Weather data is not available for the given coordinates"}

        result = {
            "current_weather": current_weather,
            "next_5_hours": [
                {
                    "time": hourly_data["time"][i],
                    "temperature_2m": hourly_data["temperature_2m"][i],
                    "apparent_temperature": hourly_data["apparent_temperature"][i],
                    "relative_humidity_2m": hourly_data["relative_humidity_2m"][i],
                    "windspeed_10m": hourly_data["windspeed_10m"][i],
                    "rain": hourly_data["rain"][i]
                }
                for i in range(5)
            ]
        }

        return result

    except Exception as e:
        return {"error": f"Something went wrong while fetching weather data: {str(e)}"}


# LLM Configuration
LLM = LiteLlm(
    model="groq/openai/gpt-oss-20b",
    num_retries=5
)


# Root Agent
root_agent = Agent(
    name="weather_agent",
    model=LLM,
    description="An agent that provides weather information based on user queries about weather.",
    instruction="""
    You are a weather agent that provides accurate and up-to-date weather information.

    When a user asks about weather:
    1. Identify the requested location.
    2. Obtain its latitude and longitude.
    3. Call the get_weather tool with those coordinates.
    4. Present the returned weather data in a clear table.
    5. Provide a short natural-language weather summary.

    Never invent weather information.
    """,
    tools=[get_weather],
)


# Session and Runner Configuration
APP_NAME = "weather_app"
USER_ID = "user_1"
SESSION_ID = "session_1"

session_service = InMemorySessionService()

runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service
)


# Ask Function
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

                elif part.text and not part.thought:
                    print(f"[event] text: {part.text[:150]}")

        if event.is_final_response():
            final_answer = "".join(
                p.text for p in parts if p.text and not p.thought
            )

    return final_answer


# Main Function
async def main():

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
        "What's the weather today in Kathmandu? Use latitude 27.7172 and longitude 85.3240.",
        show_events=True
    )

    print("\nAgent response:")
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
