from flask import Flask, request, jsonify

from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import os
import json
from datetime import datetime

app = Flask(__name__)

# In-memory session storage
sessions = {}


# Zodiac sign calculation
def get_zodiac_sign(birth_date):
    date = datetime.strptime(birth_date, "%Y-%m-%d")
    month = date.month
    day = date.day

    if (month == 3 and day >= 21) or (month == 4 and day <= 19):
        return "Aries"
    elif (month == 4 and day >= 20) or (month == 5 and day <= 20):
        return "Taurus"
    elif (month == 5 and day >= 21) or (month == 6 and day <= 20):
        return "Gemini"
    elif (month == 6 and day >= 21) or (month == 7 and day <= 22):
        return "Cancer"
    elif (month == 7 and day >= 23) or (month == 8 and day <= 22):
        return "Leo"
    elif (month == 8 and day >= 23) or (month == 9 and day <= 22):
        return "Virgo"
    elif (month == 9 and day >= 23) or (month == 10 and day <= 22):
        return "Libra"
    elif (month == 10 and day >= 23) or (month == 11 and day <= 21):
        return "Scorpio"
    elif (month == 11 and day >= 22) or (month == 12 and day <= 21):
        return "Sagittarius"
    elif (month == 12 and day >= 22) or (month == 1 and day <= 19):
        return "Capricorn"
    elif (month == 1 and day >= 20) or (month == 2 and day <= 18):
        return "Aquarius"
    elif (month == 2 and day >= 19) or (month == 3 and day <= 20):
        return "Pisces"


# ----------------------------
# Load knowledge base (TXT)
# ----------------------------
loader = DirectoryLoader("data/", glob="**/*.txt")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = text_splitter.split_documents(documents)


# ----------------------------
# Load JSON knowledge base
# ----------------------------
with open("data/zodiac_personality.json", "r") as f:
    zodiac_data = json.load(f)

with open("data/planetary_traits.json", "r") as f:
    planetary_data = json.load(f)

# Convert JSON into LangChain Documents
for key, value in zodiac_data.items():
    texts.append(
        Document(
            page_content=f"Zodiac {key}: {json.dumps(value)}",
            metadata={"source": "zodiac_personality.json"}
        )
    )

for key, value in planetary_data.items():
    texts.append(
        Document(
            page_content=f"Planet {key}: {value}",
            metadata={"source": "planetary_traits.json"}
        )
    )


# ----------------------------
# Embeddings + Chroma DB
# ----------------------------
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

vectorstore = Chroma.from_documents(texts, embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# ----------------------------
# LLM Setup
# ----------------------------
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7
)

prompt = ChatPromptTemplate.from_template("""
You are an astrology assistant.

Answer ONLY using the context provided.
If the answer is not found in the context, respond politely and say you don't have enough information.

<context>
{context}
</context>

User question:
{question}

Answer:
""")


def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


qa_chain = (
    {
        "context": lambda x: format_docs(retriever.get_relevant_documents(x["question"])),
        "question": lambda x: x["question"]
    }
    | prompt
    | llm
    | StrOutputParser()
)


# ----------------------------
# Flask API Route
# ----------------------------
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()

    session_id = data["session_id"]
    message = data["message"]
    user_profile = data["user_profile"]

    zodiac = get_zodiac_sign(user_profile["birth_date"])

    # Session memory
    if session_id not in sessions:
        sessions[session_id] = []

    context = sessions[session_id]

    # Build question prompt
    full_input = f"""
User zodiac sign: {zodiac}

Conversation history:
{' '.join(context)}

User question:
{message}
"""

    # Generate response
    response = qa_chain.invoke({"question": full_input})

    # Update session memory
    context.append(f"User: {message}")
    context.append(f"AI: {response}")

    # Stub for Hindi translation
    if user_profile.get("preferred_language") == "hi":
        response = response  # still English

    return jsonify({
        "response": response,
        "zodiac": zodiac
    })


if __name__ == "__main__":
    app.run(debug=True)
