import os
from pinecone import Pinecone
from dotenv import load_dotenv
import time
# NOVA IMPORTAÇÃO
from langchain_huggingface import HuggingFaceEmbeddings

diretorio_atual = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(diretorio_atual, '.env')
load_dotenv(dotenv_path=env_path)

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_HOST = os.getenv("PINECONE_HOST")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "brito-ai")

# Inicializa embeddings globalmente para não recarregar a cada busca
print("Inicializando modelo de embeddings para busca (HuggingFace)...")
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def inicializar_pinecone():
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        index = pc.Index(INDEX_NAME, host=PINECONE_HOST)
        return index
    except Exception as e:
        print(f"Erro Pinecone: {e}")
        raise

def gerar_embedding(texto):
    """Gera embedding localmente com HuggingFace"""
    try:
        return embeddings_model.embed_query(texto)
    except Exception as e:
        print(f"Erro embedding: {e}")
        raise

def buscar_documentos(query, top_k=5):
    if not query or not query.strip(): return []
        
    try:
        query_processada = query.strip()
        
        # Gera embedding da pergunta (Localmente)
        query_embedding = gerar_embedding(query_processada)
        
        index = inicializar_pinecone()
        
        # Busca no Pinecone
        resultados = index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        documentos = []
        for match in resultados.matches:
            if match.metadata:
                documentos.append({
                    "id": match.id,
                    "score": match.score,
                    "arquivo": match.metadata.get("arquivo", ""),
                    "texto": match.metadata.get("texto", ""),
                    "secao": match.metadata.get("secao", "")
                })
        
        return documentos
        
    except Exception as e:
        print(f"Erro na busca: {e}")
        return []