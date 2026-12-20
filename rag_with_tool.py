
from dotenv import load_dotenv
import os
import json
from groq import Groq
from create_vectors1 import extract_text_from_pdf, embed_text, vector_index

load_dotenv(override=True)
groq_api_key = os.getenv("GROQ_API_KEY")

print("Key loaded:", bool(groq_api_key))
print("Key length:", len(groq_api_key) if groq_api_key else 0)

groq_client = Groq(api_key=groq_api_key)

system_prompt = {
    "role": "system",
    "content": "You are a helpful assistant that answers general questions using your own knowledge. For questions related to uploaded student documents, use the search_student_docs tool to retrieve relevant information. Do not use the tool for greetings, casual conversation, or general knowledge questions."
}


def search_student_docs(query):
    query_vector = embed_text(query)

    similar_student_docs = vector_index.query(
        vector=query_vector,
        top_k=2,
        include_metadata=True
    )

    similar_student_texts = ""

    for match in similar_student_docs.matches:
        similar_student_texts += match.metadata["text"] + "\n"

    return similar_student_texts


tools = [
    {
        "type": "function",
        "function": {
            "name": "search_student_docs",
            "description": "Search uploaded student documents when the user asks questions that require information from those documents. Do not use for greetings or general knowledge questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question to search in student documents."
                    }
                },
                "required": ["query"]
            }
        }
    }
]

function_to_call = {
    "search_student_docs": search_student_docs
}


def run_agent(user_query):

    user_prompt = {
        "role": "user",
        "content": user_query
    }

    messages = [system_prompt, user_prompt]

    groq_response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )

    llm_answer = groq_response.choices[0].message
    tool_call_decisions = llm_answer.tool_calls

    if tool_call_decisions:

        messages.append(llm_answer)

        for tool_call in tool_call_decisions:

            tool_call_id = tool_call.id
            function_name = tool_call.function.name

            function_arguments = json.loads(
                tool_call.function.arguments
            )

            print(
                f"Calling function {function_name} "
                f"with arguments {function_arguments}"
            )

            function_response = function_to_call[function_name](
                **function_arguments
            )

            tool_call_response_prompt = {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": function_name,
                "content": function_response
            }

            messages.append(tool_call_response_prompt)

        groq_response = groq_client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages
        )

        result = groq_response.choices[0].message.content

    else:
        result = llm_answer.content

    return result


user_query = input("Enter your question: ")

result = run_agent(user_query)

print(f"Answer: {result}")
