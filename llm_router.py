from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List
import os
import time
from pinecone_utils import buscar_documentos
# NOVAS IMPORTAÇÕES PARA GROQ
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

router = APIRouter()

# Configuração do LLM (Groq)
# O modelo 'llama-3.1-70b-versatile' é muito bom. Se der erro, tente 'llama3-70b-8192'
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
llm = ChatGroq(
    temperature=0.3, 
    model_name="llama-3.3-70b-versatile", 
    api_key=GROQ_API_KEY
)

class QuestionRequest(BaseModel):
    question: str
    max_results: int = 15

class QuestionResponse(BaseModel):
    answer: str
    sources: List[dict]

@router.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    start_time = time.time()
    
    try:
        print(f"[Groq] Pergunta: '{request.question}'")
        
        # 1. Busca documentos relevantes (Embeddings Locais -> Pinecone)
        docs = buscar_documentos(request.question, request.max_results)
        
        if not docs:
            return QuestionResponse(answer="Não encontrei informações nos contratos sobre isso.", sources=[])

        # 2. Monta o contexto
        contexto_texto = "\n\n".join(
            f"--- Documento: {d['arquivo']} ---\n{d['texto']}" 
            for d in docs
        )

        # 3. Monta o Prompt para o Llama 3 (via Groq)
        system_prompt = """Você é um advogado assistente AI especializado em análise de contratos.
        Sua tarefa é cruzar informações: identifique o arquivo correto baseado no nome da pessoa e procure o valor dentro dos trechos desse mesmo arquivo.
        Use APENAS o contexto fornecido.
        Se a informação não estiver no contexto, diga que não sabe.
        Cite o nome do arquivo de onde tirou a informação."""

        user_prompt = f"""Contexto:\n{contexto_texto}\n\nPergunta: {request.question}"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        # 4. Chama a Groq
        print(f"[Groq] Gerando resposta com Llama 3...")
        resposta_ai = llm.invoke(messages)
        
        return QuestionResponse(
            answer=resposta_ai.content,
            sources=[{"filename": d["arquivo"], "text": d["texto"]} for d in docs]
        )
        
    except Exception as e:
        print(f"[Groq] Erro: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))