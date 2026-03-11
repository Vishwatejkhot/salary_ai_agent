from langchain_groq import ChatGroq
from langchain_classic.memory import ConversationBufferMemory
from dotenv import load_dotenv
load_dotenv()
from src.rag_pipeline import retrieve_docs
import os 

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="openai/gpt-oss-120b"
)
memory = ConversationBufferMemory() 

def chat_with_ai(query):

    docs = retrieve_docs(query)

    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
You are an expert AI Career Assistant and Salary Prediction Advisor.

Your role is to help users understand:
- AI and Machine Learning careers
- Skills required for high-paying AI jobs
- Factors affecting salary in AI/ML roles
- Guidance on improving career prospects

Use the provided context to answer the user's question.

Context:
{context}

User Question:
{query}

Instructions:
1. Provide a clear explanation.
2. Use bullet points if listing skills or factors.
3. Be concise and practical.
4. If context is insufficient, answer using general AI career knowledge.

Answer:
"""

    response = llm.invoke(prompt)

    return response.content