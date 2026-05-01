from langchain_docling import DoclingLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_community.vectorstores.utils import filter_complex_metadata
import json

def load_document(file_path):
    loader = DoclingLoader(file_path=file_path)
    documents = loader.load()
    print(f"haha {documents}")
    return documents

def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)
    return chunks

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def create_vectorstore(chunks):
    filtered_chunks = filter_complex_metadata(chunks)  
    vectorstore = Chroma.from_documents(
        documents=filtered_chunks,  
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    return vectorstore
 
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

def get_retriever(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    return retriever

def generate_questions(retriever, topic, n_questions):
    prompt = PromptTemplate.from_template(
        """Generate {n_questions} MCQ questions from the context below.

    Context: {context}
    Topic: {topic}

    Return ONLY a valid JSON array. No explanation. No markdown.
    Format:
    [
    {{
        "level": "EASY or MEDIUM or HARD",
        "subject": "<subject name>",
        "topic": "<topic name>",
        "main_language": "English or Hindi",
        "main": {{
        "title": "<question text>",
        "options": ["option1", "option2", "option3", "option4"],
        "answer": "<exact matching option>",
        "description": "<1-2 line explanation>"
        }}
    }}
    ]"""
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {
            "context": RunnableLambda(lambda x: x["topic"]) | retriever | format_docs,
            "topic": RunnableLambda(lambda x: x["topic"]),
            "n_questions": RunnableLambda(lambda x: x["n_questions"]),
        }
        | prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(lambda x: json.loads(x)) 
    )

    return chain.invoke({"topic": topic, "n_questions": n_questions})

def process_document(file_path, job_id, jobs):
    try:
        jobs[job_id] = {"status": "processing", "result": None}
        
        documents = load_document(file_path)
        chunks = chunk_documents(documents)
        vectorstore = create_vectorstore(chunks)
        
        jobs[job_id] = {"status": "completed", "result": "Document processed successfully"}
        return vectorstore
    except Exception as e:
        jobs[job_id] = {"status": "failed", "result": str(e)}