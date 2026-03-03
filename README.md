# Chat RAG com PostgreSQL

Sistema de chat que responde perguntas baseado em documentos PDF usando RAG (Retrieval Augmented Generation) com LangChain, OpenAI e PostgreSQL.

## Requisitos

- **Docker**
- **Docker Compose**
- **Python**
- **Chave de API OpenAI**

## Quick Start

### 1. Clone o repositório:

```bash
git clone https://github.com/m4rcone/langchain-postgres-rag.git
cd langchain-postgres-rag
```

### 2. Configure o ambiente:

Crie um arquivo `.env` na raiz do projeto baseado no arquivo `.env.example`.

### 3. Inicie o Docker:

```bash
docker-compose up -d
```

### 4. Instale as dependências:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 5. Execute o sistema:

**Ingerir PDF (primeira vez):**

```bash
python3 src/ingest.py
```

**Iniciar o chat:**

```bash
python3 src/chat.py
```

## Uso

- Digite suas perguntas no chat
- O sistema busca documentos (chunks) relevantes do PDF e responde com base no contexto
- Para sair: digite `sair`
