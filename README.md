# GenAI & RAG — Promessa ou Contradição? (LED)

Repositório da frente de **GenAI & RAG** do projeto **Promessa ou Contradição? (LED)**. O pipeline consome chunks no contrato **Silver V1** (DataEng) e produz artefatos estruturados, versionados e rastreáveis prontos para consumo pelo **Evaluation Runner (EV-1 / EV-2)** sem edição manual.

O projeto é operado via linha de comando (CLI) e organizado em três pipelines independentes:

1. **`pipelines.extraction` (AI-1):** extração estruturada de propostas (`ProposalSchema v0.1`) com validação Pydantic, execução concorrente, `--resume`, logs por run e registro de falhas.
2. **`pipelines.retrieval` (AI-2):** indexação versionada no PostgreSQL (`pgvector` + `tsvector`), busca `vector` e `keyword` no contrato de E3.1 e geração do pool cego para anotação de `retrieval_gold_v1` (EV-1).
3. **`pipelines.rag` (AI-2):** primeiro RAG e classificação estruturada de relações entre propostas com evidências obrigatórias (modo `--mode rag` e `--mode no-rag` para E3.2).

---

## Estrutura do Repositório

```text
genai_rag_research_elections/
├── shared/                              # Configurações, validação Silver V1 e utilitários de artefatos
│   ├── config.py
│   ├── silver.py
│   └── artifacts.py
├── pipelines/
│   ├── extraction/                      # AI-1: Structured Extraction & Proposal Dataset
│   ├── retrieval/                       # AI-2: Postgres/pgvector, Vector, Keyword e Pool EV-1
│   └── rag/                             # AI-2: Primeiro RAG & Classificação de Relações
├── scripts/                             # Setup local (download do modelo de embedding, mock seed)
├── tests/                               # Smoke tests e testes de conectividade
├── data/
│   ├── mocks/                           # Fixtures leves versionadas (Silver mock e queries mock)
│   └── outputs/                         # Saídas geradas (ignoradas no Git)
├── docs/                                # Diagramas de schema e notas locais
├── docker-compose.yml                   # PostgreSQL 16 + pgvector
└── requirements.txt
```

---

## Pré-requisitos e Setup

* Python 3.10+
* Docker e Docker Compose
* Chave de API do Google AI Studio (`GEMINI_API_KEY`) para `extraction` e `rag`

1. **Crie o ambiente virtual e instale as dependências:**

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

2. **Configure o `.env`:** copie `.env.example` para `.env` e preencha suas credenciais (ex.: `GEMINI_API_KEY` e `GEMINI_MODEL_ID=gemini-3.1-flash-lite`).

3. **Suba o PostgreSQL com `pgvector`:**

```bash
docker compose up -d
```

4. **Baixe o modelo de embedding local (uma única vez):**

```bash
python -m scripts.download_embedding_model
```

> **Importante:** execute todos os comandos a partir da raiz do repositório usando `python -m ...` para garantir a resolução correta dos imports de `shared/` e `pipelines/`.

---

## Como Executar os Pipelines

### 1. Retrieval (Vector, Keyword e Pool EV-1)

```bash
# Inicializa tabela com índices HNSW + GIN, ingere a Silver e roda Vector Search
python -m pipelines.retrieval \
  --reset-db \
  --input data/mocks/silver_dataset.parquet \
  --strategy vector \
  --top-k 5 \
  --output data/outputs/retrieval/vector_mock.jsonl

# Roda Keyword baseline sobre os mesmos chunks (sem recarregar modelo nem reingerir)
python -m pipelines.retrieval \
  --skip-setup \
  --skip-ingest \
  --strategy keyword \
  --top-k 5 \
  --output data/outputs/retrieval/keyword_mock.jsonl

# Gera o pool deduplicado (planilha cega para EV-1 + JSONLs Vector/Keyword para EV-2)
python -m pipelines.retrieval \
  --skip-setup \
  --skip-ingest \
  --queries-file data/mocks/queries_mock.jsonl \
  --top-k 5 \
  --export-pool-dir data/outputs/retrieval/pool_mock
```

### 2. Extração Estruturada (AI-1)

```bash
# Smoke test em 1 chunk
python -m tests.smoke_test_extraction --row 0

# Extração em lote (--max-workers 1 por causa do free tier no provedor da API do LLM)
python -m pipelines.extraction \
  --input data/mocks/silver_dataset.parquet \
  --limit 5 \
  --max-workers 1

# Retomada incremental (pula chunks já processados para a mesma config)
python -m pipelines.extraction \
  --input data/mocks/silver_dataset.parquet \
  --limit 15 \
  --max-workers 1 \
  --resume
```

### 3. Primeiro RAG e Classificação de Relações (AI-2)

```bash
# Baseline sem RAG (E3.2) para um par específico
python -m pipelines.rag \
  --mode no-rag \
  --chunk-a PRES_001_p10_c004 \
  --chunk-b PRES_001_p10_c005

# Com RAG (mesmo par + Top-K contexto recuperado)
python -m pipelines.rag \
  --mode rag \
  --strategy vector \
  --top-k 2 \
  --chunk-a PRES_001_p10_c004 \
  --chunk-b PRES_001_p10_c005

# Fluxo ponta a ponta (chunk âncora -> Top-K -> classificação com evidências)
python -m pipelines.rag \
  --mode rag \
  --strategy vector \
  --top-k 2 \
  --anchor-chunk PRES_001_p10_c004 \
  --request-delay 4
```

---

## Contratos de Entrada e Saída

* **Entrada (Silver V1):** `.parquet` ou `.json` contendo `chunk_id`, `document_id`, `page` ($\ge 1$), `section` (anulável), `chunk_index`, `text`, `n_chars` e `dataset_version`. Para migrar do mock para a Silver real, basta apontar `--input` para o novo arquivo.
* **Provenance:** `chunk_id`, `document_id`, `page` e `dataset_version` nunca são gerados pelo LLM; são copiados diretamente da Silver ou do PostgreSQL.
* **Saídas (`data/outputs/`):**
  * `extraction/`: `predictions.jsonl` (contrato EV-2), `proposals.parquet` (Proposal Dataset), `failures.jsonl` e `logs/<run_id>.json`.
  * `retrieval/`: `vector_outputs.jsonl`, `keyword_outputs.jsonl`, `retrieval_pool_for_annotation.csv` (EV-1), `retrieval_pool_audit.csv` e `pool_summary.json`.
  * `rag/`: `predictions.jsonl` (com `label`, `rationale`, `context_chunk_ids` e `evidence` validada), `failures.jsonl` e `logs/<run_id>.json`.