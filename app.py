from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from rag import RAG

app = FastAPI()
rag = RAG(mode="hybrid", rerank=False)

class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/ask")
def ask(query: Query):
    try:
        return rag.answer(query.question)
    except Exception as e:
        print(e)
        raise HTTPException(502, "The model request failed. Try again.")