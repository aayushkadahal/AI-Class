from dotenv import load_dotenv
import os
from groq import Groq
from create_vectors1 import extract_text_from_pdf, embed_text, vector_index     

load_dotenv(override=True)
groq_api_key = os.getenv("GROQ_API_KEY")

print("Key loaded:", bool(groq_api_key))
print("Key length:", len(groq_api_key) if groq_api_key else 0)

groq_client = Groq(api_key=groq_api_key)
system_prompt = {
    "role": "system",
    "content": "You are a helpful assistant that answers questions based on the provided context."
}
user_query = input("Enter your question: ")
query_vector=embed_text(user_query)
similar_student_docs=vector_index.query(
    vector=query_vector,
    top_k=2,
    include_metadata=True
)
similar_student_texts =""
for match in similar_student_docs.matches:
    similar_student_texts += match.metadata["text"] + "\n"

user_prompt = {
    "role": "user",
    "content": f"""User_Query: {user_query}
    Relevant  Student document whree you can answer the question: {similar_student_texts}"""
}
groq_response = groq_client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[system_prompt, user_prompt]
)
result = groq_response.choices[0].message.content
print(f"Answer: {result}")