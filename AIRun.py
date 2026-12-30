
import os
import hashlib

from pathlib import Path
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent


# ==========================================
# 1. INITIAL CONFIGURATION
# ==========================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DOC_DIR = BASE_DIR / "documents"
DB_DIR = BASE_DIR / "chroma_db"

DOC_DIR.mkdir(exist_ok=True)

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_retries=2
)

# ==========================================
# 2. INITIALIZE EMBEDDINGS
# ==========================================

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ==========================================
# 3. INITIALIZE CHROMA VECTOR DATABASE
# ==========================================

vector_store = Chroma(
    collection_name="nhs_annual_leave_policy",
    embedding_function=embeddings,
    persist_directory=str(DB_DIR)
)

# ==========================================
# 4. PDF INGESTION
# ==========================================

def calculate_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


def ingest_pdfs():

    pdf_files = list(DOC_DIR.glob("*.pdf"))

    if not pdf_files:
        raise ValueError("No PDF files found in documents folder!")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    for pdf_path in pdf_files:

        source = pdf_path.relative_to(BASE_DIR).as_posix()
        file_hash = calculate_file_hash(pdf_path)

        existing = vector_store.get(
            where={"source": source},
            include=["metadatas"]
        )

        existing_hashes = {
            metadata.get("file_hash")
            for metadata in existing["metadatas"]
        }

        # Skip unchanged PDFs
        if existing["ids"] and existing_hashes == {file_hash}:

            print(f"Already indexed: {pdf_path.name}")
            continue

        # Remove old chunks if PDF has changed
        if existing["ids"]:

            print(f"Updating: {pdf_path.name}")

            vector_store.delete(
                where={"source": source}
            )

        else:

            print(f"New PDF found: {pdf_path.name}")

        # Load PDF
        loader = PyPDFLoader(str(pdf_path))

        documents = loader.load()

        # Add metadata
        for document in documents:

            document.metadata["source"] = source
            document.metadata["file_hash"] = file_hash

        # Split PDF
        chunks = text_splitter.split_documents(documents)

        # Store embeddings
        vector_store.add_documents(
            documents=chunks
        )

        print(f"Successfully indexed: {pdf_path.name}")

    print("\nPDF ingestion completed!")


# Run ingestion
print("Checking PDF documents...")
ingest_pdfs()


# ==========================================
# 5. RETRIEVAL TOOL
# ==========================================

@tool
def retrieve_context(query: str):
    """
    Search all indexed PDF documents and retrieve
    relevant information for the user's question.
    """

    similar_docs = vector_store.similarity_search(
        query,
        k=4
    )

    if not similar_docs:
        return "No relevant information found."

    data = []

    for doc in similar_docs:

        page_number = doc.metadata.get("page")

        # PyPDFLoader uses zero-based page numbers
        if page_number is not None:
            page_number += 1

        data.append(f"""
Source: {doc.metadata.get('source', 'Unknown')}
Page: {page_number if page_number is not None else 'Unknown'}

Content:
{doc.page_content}
""")

    return "\n\n".join(data)


# ==========================================
# 6. AGENT SYSTEM PROMPT
# ==========================================

prompt = """
You are an intelligent document assistant.

You answer questions using the indexed PDF documents.

Instructions:

1. Always use retrieve_context before answering
   questions about the documents.

2. Use the retrieved document content as your
   primary source of information.

3. Never invent policy information.

4. If the information is not available in the
   retrieved documents, clearly say so.

5. Include the PDF filename and page number
   when providing an answer.

6. If the user asks a follow-up question,
   consider the previous conversation as context.

7. Give clear and easy-to-understand answers.
"""


# ==========================================
# 7. CREATE LANGCHAIN AGENT
# ==========================================

agent = create_agent(
    model,
    tools=[retrieve_context],
    system_prompt=prompt
)


# ==========================================
# 8. RUNTIME CHATBOT
# ==========================================

print("\n====================================")
print("       WELCOME TO RAG AI")
print("====================================")

print("Your PDF documents are ready.")
print("You can now ask your questions.")

print("Type 'exit' to close the application.")

print("====================================\n")


# Maintain conversation history
messages = []

while True:

    query = input("\nHow can I assist you today?: ").strip()

    if query.lower() in ["exit", "quit", "bye"]:

        print("\nRAG: Thank you for using RAG AI!")
        break

    if not query:
        continue

    try:

        # Add user question to conversation
        messages.append(
            HumanMessage(content=query)
        )

        print("\nAgent is thinking...\n")

        # Execute agent
        response = agent.invoke({
            "messages": messages
        })

        # Update conversation history
        messages = response["messages"]

        # Get final AI response
        answer = messages[-1].content

        print("Answer:", answer)

    except Exception as error:

        print("\nAn error occurred:", error)
