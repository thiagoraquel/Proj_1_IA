import os
import sys
from dotenv import load_dotenv
from pinecone import Pinecone
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
# NOVA IMPORTAÇÃO: Embeddings locais
from langchain_huggingface import HuggingFaceEmbeddings

# Obtém o caminho absoluto do diretório atual
diretorio_atual = os.path.dirname(os.path.abspath(__file__))

# Carrega as variáveis de ambiente
env_path = os.path.join(diretorio_atual, '.env')
load_dotenv(dotenv_path=env_path)

# Configurações
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_HOST = os.getenv("PINECONE_HOST")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "brito-ai")

# Inicializa o modelo de embeddings LOCAL (HuggingFace)
# Isso baixa um modelo pequeno (~80MB) e roda na sua CPU
print("Carregando modelo de embeddings local (all-MiniLM-L6-v2)...")
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def inicializar_pinecone():
    """Inicializa a conexão com o Pinecone."""
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        index = pc.Index(PINECONE_INDEX_NAME, host=PINECONE_HOST)
        stats = index.describe_index_stats()
        print(f"Conexão Pinecone OK! Total de vetores: {stats.get('total_vector_count', 0)}")
        return index
    except Exception as e:
        print(f"Erro ao inicializar Pinecone: {e}")
        sys.exit(1)

def gerar_embedding_local(texto):
    """Gera embedding usando HuggingFace localmente."""
    # O método embed_query retorna uma lista de floats (vetor)
    return embeddings_model.embed_query(texto)

def processar_contrato(caminho_pdf):
    if not os.path.exists(caminho_pdf):
        print(f"ERRO: Arquivo {caminho_pdf} não encontrado!")
        return 0
    
    nome_arquivo = os.path.basename(caminho_pdf)
    print(f"Processando contrato: {nome_arquivo}")
    
    index = inicializar_pinecone()
    
    try:
        loader = PyPDFLoader(caminho_pdf)
        dados = loader.load()
        
        # Chunking
        splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "CLÁUSULA", "Cláusula", ". ", " ", ""],
        chunk_size=1000, # <--- Dobramos o tamanho!
        chunk_overlap=200 # <--- Aumentamos a repetição para garantir contexto
        )
        documentos = splitter.split_documents(dados)
        
        print(f"Dividido em {len(documentos)} chunks. Gerando embeddings locais...")
        
        for i, doc in enumerate(documentos):
            texto = doc.page_content
            
            # Identificação básica de seção
            secao = "Geral"
            texto_lower = texto.lower()
            if "locador" in texto_lower: secao = "Identificação"
            elif "valor" in texto_lower or "aluguel" in texto_lower: secao = "Pagamento"
            
            metadata = {
                "arquivo": nome_arquivo,
                "texto": texto,
                "pagina": doc.metadata.get("page", 0),
                "secao": secao,
                "posicao": i
            }
            
            id = f"{nome_arquivo.replace('.pdf', '')}_{i}"
            
            # AQUI A MÁGICA: Gera embedding localmente sem custo
            embedding = gerar_embedding_local(texto)
            
            index.upsert(vectors=[(id, embedding, metadata)])
            
            # Pequeno delay para não sobrecarregar a CPU se for muito rápido
            if i % 10 == 0:
                print(f"  Processando chunk {i+1}/{len(documentos)}...")
        
        print(f"Contrato {nome_arquivo} processado com sucesso!")
        return len(documentos)
        
    except Exception as e:
        print(f"ERRO ao processar contrato {nome_arquivo}: {e}")
        return 0

def processar_pasta_contratos(pasta="./contratos"):
    if not os.path.exists(pasta):
        print(f"ERRO: Pasta {pasta} não encontrada!")
        return 0
        
    total_contratos = 0
    for nome_arquivo in os.listdir(pasta):
        if nome_arquivo.lower().endswith('.pdf'):
            caminho_completo = os.path.join(pasta, nome_arquivo)
            if processar_contrato(caminho_completo) > 0:
                total_contratos += 1
    return total_contratos

if __name__ == "__main__":
    if len(sys.argv) > 1:
        processar_contrato(sys.argv[1])
    else:
        processar_pasta_contratos()