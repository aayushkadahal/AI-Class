
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
import os
import pymupdf
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

# Initialize Pinecone
pinecone_client = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

# Initialize Gemini
gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Pinecone index configuration
INDEX_NAME = "broadway-class-vectors"

# Check if index exists
existing_indexes = pinecone_client.list_indexes().names()

if INDEX_NAME not in existing_indexes:
    pinecone_client.create_index(
        name=INDEX_NAME,
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

# Connect to Pinecone index
vector_index = pinecone_client.Index(INDEX_NAME)


# Extract text from PDF
def extract_text_from_pdf(pdf_path):

    doc = pymupdf.open(pdf_path)
    text = ""

    for page in doc:
        text += page.get_text()

    doc.close()

    return text


# Generate embeddings using Gemini
def embed_text(text):

    response = gemini_client.models.embed_content(
        model="gemini-embedding-2",
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=768
        )
    )

    vector = response.embeddings[0].values

    return vector


# Upsert vectors into Pinecone
def upsert_vector_to_pinecone(document_texts):

    upsert_data = []

    for doc_text in document_texts:

        record_id = doc_text["metadata"]["id"]

        vector = embed_text(doc_text["text"])

        metadata = {
            "text": doc_text["text"],
            "source": doc_text["metadata"]["source"]
        }

        upsert_data.append({
            "id": record_id,
            "values": vector,
            "metadata": metadata
        })

    if upsert_data:
        vector_index.upsert(vectors=upsert_data)


# Main execution
if __name__ == "__main__":

    pdf_path = r"C:\Users\LOQ\Desktop\AI Class\Project B\documents"

    document_files = os.listdir(pdf_path)

    document_texts = []

    for file_name in document_files:

        if file_name.lower().endswith(".pdf"):

            full_pdf_path = os.path.join(
                pdf_path,
                file_name
            )

            text = extract_text_from_pdf(full_pdf_path)

            if not text.strip():
                print(f"Skipping empty PDF: {file_name}")
                continue

            document_texts.append({
                "text": text,
                "metadata": {
                    "id": os.path.splitext(file_name)[0],
                    "source": file_name
                }
            })

    if document_texts:
        upsert_vector_to_pinecone(document_texts)

        print(
            "Successfully vectorized and uploaded "
            "the documents into Pinecone!"
        )
    else:
        print("No PDF documents found!")
