from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title='LLM Doc Assistant (RAG-lite)')

docs: List[str] = []
vectorizer = TfidfVectorizer(stop_words='english')
matrix = None

@app.post('/upload')
async def upload(files: List[UploadFile] = File(...)):
    global docs, matrix
    for f in files:
        text = (await f.read()).decode(errors='ignore')
        docs.append(text)
    matrix = vectorizer.fit_transform(docs) if docs else None
    return {'documents': len(docs)}

@app.post('/ask')
async def ask(q: str = Form(...), k: int = Form(3)):
    if not docs:
        return JSONResponse({'error': 'No documents uploaded yet.'}, status_code=400)
    qv = vectorizer.transform([q])
    sims = cosine_similarity(qv, matrix)[0]
    top = sims.argsort()[::-1][:k]
    chunks = [docs[i][:500] for i in top]
    return {'answer': '\n\n---\n\n'.join(chunks), 'matches': len(top)}
