import os
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List
import uvicorn
from pinecone import Pinecone
# Importa o modelo local já configurado no utils para economizar memória
from pinecone_utils import gerar_embedding, inicializar_pinecone

diretorio_atual = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(diretorio_atual, '.env')
load_dotenv(dotenv_path=env_path)

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "brito-ai")
PINECONE_HOST = os.getenv("PINECONE_HOST")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Variável global para o índice
index = None

def garantir_conexao():
    global index
    try:
        if index is None:
            pc = Pinecone(api_key=PINECONE_API_KEY)
            index = pc.Index(PINECONE_INDEX_NAME, host=PINECONE_HOST)
        return True
    except Exception as e:
        print(f"Erro conexão: {e}")
        return False

app = FastAPI(title="Contratus AI API (Free)", version="2.0.0")

# Importação do Roteador LLM (que agora usa Groq)
from llm_router import router as llm_router
app.include_router(llm_router, prefix="/llm", tags=["LLM"])

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ContratoResponse(BaseModel):
    arquivo: str
    texto: str
    score: float = 0.0

class SearchResponse(BaseModel):
    resultados: List[ContratoResponse]
    total: int

@app.get("/")
def read_root():
    return {"status": "online", "mode": "Free/Groq + HuggingFace"}

@app.get("/contratos/busca", response_model=SearchResponse)
def buscar_contratos(
    q: str = Query(..., description="Consulta"),
    limit: int = Query(5)
):
    global index
    garantir_conexao()
    
    try:
        # 1. Gera embedding da pergunta LOCALMENTE
        vector = gerar_embedding(q)
        
        # 2. Busca no Pinecone
        results = index.query(vector=vector, top_k=limit, include_metadata=True)
        
        res_formatado = []
        for match in results.matches:
            res_formatado.append(ContratoResponse(
                arquivo=match.metadata.get("arquivo", ""),
                texto=match.metadata.get("texto", ""),
                score=match.score
            ))
            
        return SearchResponse(resultados=res_formatado, total=len(res_formatado))
        
    except Exception as e:
        print(f"Erro busca: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/contratos", response_model=SearchResponse)
def listar_contratos(
    skip: int = Query(0, description="Pular X registros"),
    limit: int = Query(10, description="Total de registros")
):
    global index
    garantir_conexao()
    
    try:
        # Cria um vetor "fantasma" de zeros apenas para puxar qualquer coisa do banco
        # Importante: Tamanho 384 para bater com o modelo MiniLM
        dummy_vector = [0.0] * 384
        
        # Pede ao Pinecone os documentos (sem buscar por similaridade real)
        results = index.query(
            vector=dummy_vector,
            top_k=limit + skip,
            include_metadata=True
        )
        
        res_formatado = []
        # Pula os 'skip' primeiros e pega o resto
        matches = results.matches[skip:] if results.matches else []
        
        for match in matches:
            res_formatado.append(ContratoResponse(
                arquivo=match.metadata.get("arquivo", "Desconhecido"),
                texto=match.metadata.get("texto", "")[:200] + "...", # Mostra só o começo
                score=match.score if match.score else 0.0
            ))
            
        return SearchResponse(resultados=res_formatado, total=100) # Total estimado
        
    except Exception as e:
        print(f"Erro ao listar: {e}")
        # Retorna lista vazia em vez de quebrar
        return SearchResponse(resultados=[], total=0)

if __name__ == "__main__":
    uvicorn.run("api_pinecone:app", host="127.0.0.1", port=8000, reload=True)