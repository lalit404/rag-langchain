RAG-Langchain 

What is this project
I built a RAG pipeline to generate MCQ questions from competitive exam books using langchain framework. The problem I solved is that LLMs only know their training data and have a fixed context window — you cannot feed a 300 page book directly into an LLM prompt. My solution extracts text from any document format using Docling, which handles PDFs, DOCX, scanned pages and two column layouts. The text is broken into overlapping chunks to preserve meaning at boundaries. Each chunk is converted into a 384 dimensional vector using sentence-transformers and stored in ChromaDB. When a user specifies a topic, the topic is embedded into a vector, ChromaDB performs similarity search and returns the most relevant chunks. Those chunks are sent as context to Groq's Llama LLM which generates MCQ questions from that content. Key technical decisions I made: batch processing for memory efficiency on large files, overlap chunking to preserve meaning at boundaries, and topic based retrieval instead of processing all chunks to reduce API calls from 500+ to just one.

Tech Stack
Docling — document extraction
sentence-transformers — text embeddings
ChromaDB — vector database
Groq LLM — question generation
How to Run
Clone the repository
Create virtual environment
pip install -r requirements.txt
Add GROQ_API_KEY to .env file
python main.py
Known Limitations
Stylized chapter headings may not be detected
Mathematical formulas not extracted
Requires GPU for large scanned documents
Future Improvements
Hierarchical chunking by chapter
Metadata storage per chunk
Parallel batch processing with concurrent.futures
Redis caching for repeated documents

## API Endpoints
- POST /upload — Upload a document, returns job_id
- GET /status/{job_id} — Check processing status
- POST /generate — Generate MCQ questions from a topic

## Environment Variables
Create a .env file with:
GROQ_API_KEY=your_groq_api_key_here