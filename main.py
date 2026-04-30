from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks
from src.pipeline import generate_questions, get_retriever, process_document, embeddings
from langchain_chroma import Chroma
import uuid
import shutil

app = FastAPI()
jobs = {}

def get_vectorstore():
    return Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )

@app.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    job_id = str(uuid.uuid4())
    file_path = f"data/{file.filename}"
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    background_tasks.add_task(process_document, file_path, job_id, jobs)
    return {"job_id": job_id, "status": "processing"}

@app.get("/status/{job_id}")
def get_status(job_id: str):
    if job_id not in jobs:
        return {"error": "Job not found"}
    return jobs[job_id]

@app.post("/generate")
async def generate(
    topic: str = Form(...),
    n_questions: int = Form(10)
):
    vectorstore = get_vectorstore()
    retriever = get_retriever(vectorstore)
    questions = generate_questions(retriever, topic, n_questions)
    return {"questions": questions}