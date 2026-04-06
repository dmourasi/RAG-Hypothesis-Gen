"""
CAGE - Módulo 2: Motor Crítico de Ideação
==========================================
Responsabilidade:
  1. Recuperar chunks relevantes do ChromaDB (gaps, limitations, future works).
  2. Ler o Dicionário de Dados (CSVs) para construir a lista de variáveis disponíveis.
  3. Filtrar tokens para não estourar a janela de contexto do LLM.
  4. Enviar contexto ao LLM com System Prompt restritivo (Filtro Crítico).
  5. Retornar JSON validado pelo schema Pydantic.

Backends suportados: OpenAI (gpt-4o-mini) e Ollama (fallback local).

Dependências: chromadb, sentence-transformers, pydantic, openai, ollama
"""

from __future__ import annotations

import csv
import json
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from pydantic import BaseModel, Field, model_validator
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("cage.ideation_engine")

# ---------------------------------------------------------------------------
# Schema Pydantic — Saída Estruturada Obrigatória
# ---------------------------------------------------------------------------

class HipoteseCientifica(BaseModel):
    """
    Representa UMA hipótese científica gerada pelo CAGE.
    Todos os campos são obrigatórios. O LLM não pode omitir nenhum.
    """

    titulo_sugerido: str = Field(
        description="Título acadêmico conciso para a hipótese de pesquisa proposta."
    )
    lacuna_literatura: str = Field(
        description=(
            "Citação ou paráfrase direta do gap identificado nos PDFs que motivou a hipótese. "
            "Deve ser rastreável à literatura recuperada."
        )
    )
    variaveis_utilizadas: list[str] = Field(
        description=(
            "Lista ESTRITA das variáveis usadas na hipótese. "
            "CADA item deve ser o nome exato de uma variável presente no Dicionário de Dados fornecido. "
            "Proibido inventar variáveis."
        ),
        min_length=1,
    )
    adaptacao_feita: str = Field(
        description=(
            "Explicação de como a hipótese foi adaptada para caber dentro das variáveis disponíveis "
            "quando o que a literatura pedia originalmente não estava no Dicionário de Dados."
        )
    )
    hipotese_testavel: str = Field(
        description=(
            "Uma única frase descrevendo a hipótese de forma falsificável, "
            "adequada para futura modelagem estatística em R. "
            "Formato sugerido: 'X está positivamente/negativamente associado a Y, controlando para Z.'"
        )
    )

    @model_validator(mode="after")
    def variaveis_nao_vazias(self) -> "HipoteseCientifica":
        for v in self.variaveis_utilizadas:
            if not v.strip():
                raise ValueError("variaveis_utilizadas não pode conter strings vazias.")
        return self


# ---------------------------------------------------------------------------
# Configurações centralizadas
# ---------------------------------------------------------------------------

class LLMBackend(str, Enum):
    OPENAI = "openai"
    OLLAMA = "ollama"


@dataclass
class IdeationConfig:
    # Diretório de persistência do ChromaDB (deve coincidir com o Módulo 1)
    vectorstore_dir: Path = Path("data/vectorstore")

    # Nome da coleção (deve coincidir com o Módulo 1)
    collection_name: str = "literatura_cientifica"

    # Diretório com os CSVs que compõem o Dicionário de Dados
    csv_dir: Path = Path("data/csvs")

    # Modelo de embeddings para a consulta (deve ser o mesmo da ingestão)
    embedding_model: str = "all-MiniLM-L6-v2"

    # Backend do LLM
    backend: LLMBackend = LLMBackend.OPENAI

    # Modelo OpenAI
    openai_model: str = "gpt-4o-mini"

    # Modelo Ollama (ex: "llama3", "mistral", "phi3")
    ollama_model: str = "llama3"

    # URL base do Ollama (padrão local)
    ollama_base_url: str = "http://localhost:11434/v1"

    # Número de chunks recuperados do ChromaDB
    n_retrieval_results: int = 8

    # Limite de caracteres do contexto enviado ao LLM (Filtro de Tokens)
    max_context_chars: int = 12_000

    # Queries de busca por gaps na literatura
    gap_queries: list[str] = field(default_factory=lambda: [
        "future research directions",
        "limitations of this study",
        "gaps in the literature",
        "further investigation needed",
        "future works",
        "this study did not examine",
        "lacunas na literatura",
        "trabalhos futuros",
        "limitações do estudo",
    ])

    # Palavras-chave de exclusão: chunks que contenham QUALQUER um desses termos
    # (case-insensitive) são descartados antes de chegar ao LLM.
    # Útil para eliminar seções de referências bibliográficas, agradecimentos, etc.
    keywords_exclude: list[str] = field(default_factory=lambda: [
        "acknowledgements",
        "acknowledgments",
        "references",
        "bibliography",
        "doi:",
        "issn",
        "isbn",
        "et al.",
    ])

    # Palavras-chave de boost: chunks que contenham QUALQUER um desses termos
    # recebem um bônus no ranking (distância reduzida artificialmente).
    # Útil para priorizar chunks do seu domínio de pesquisa.
    # Personalize com termos relevantes ao seu tema.
    keywords_boost: list[str] = field(default_factory=lambda: [])

    # Fator de redução da distância para chunks com keyword de boost (0.0–1.0).
    # Ex: 0.85 reduz a distância em 15%, subindo o chunk no ranking.
    boost_factor: float = 0.85

    # Número máximo de tentativas quando o LLM usa variáveis fora do dicionário.
    # A cada retentativa, o prompt é reforçado com a lista de variáveis inválidas.
    max_retries: int = 3


# ---------------------------------------------------------------------------
# Leitor do Dicionário de Dados (CSVs)
# ---------------------------------------------------------------------------

class DataDictionary:
    """
    Lê todos os arquivos CSV em `csv_dir` e constrói o Dicionário de Dados.

    Estratégia de leitura:
    - Lê o cabeçalho (primeira linha) de cada CSV — cada coluna é uma variável.
    - Também lê uma linha de exemplo para inferir o tipo de dado.
    - Agrupa por arquivo de origem para contexto.
    """

    def __init__(self, csv_dir: Path):
        self._csv_dir = csv_dir
        self._data: dict[str, list[dict]] = {}  # {arquivo: [{nome, exemplo, tipo}]}
        self._load()

    def _load(self) -> None:
        if not self._csv_dir.exists():
            raise FileNotFoundError(
                f"Diretório de CSVs não encontrado: '{self._csv_dir}'. "
                "Crie o diretório e adicione seus arquivos de dados."
            )

        csv_files = sorted(self._csv_dir.glob("*.csv"))
        if not csv_files:
            raise ValueError(
                f"Nenhum arquivo .csv encontrado em '{self._csv_dir}'. "
                "O Dicionário de Dados está vazio — o Filtro Crítico não pode operar."
            )

        logger.info("Carregando Dicionário de Dados de %d arquivo(s)...", len(csv_files))

        for csv_path in csv_files:
            try:
                variables = self._read_csv_metadata(csv_path)
                self._data[csv_path.name] = variables
                logger.info("  '%s': %d variáveis carregadas.", csv_path.name, len(variables))
            except Exception as exc:  # noqa: BLE001
                logger.error("ERRO ao ler CSV '%s': %s. Arquivo ignorado.", csv_path.name, exc)

        if not self._data:
            raise ValueError("Nenhum CSV foi carregado com sucesso. Verifique os arquivos.")

    def _read_csv_metadata(self, csv_path: Path) -> list[dict]:
        """Extrai nome e exemplo de cada coluna do CSV."""
        variables: list[dict] = []
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []

            # Tenta ler a primeira linha de dados para exemplos
            example_row: dict = {}
            try:
                example_row = next(reader)
            except StopIteration:
                pass  # CSV sem linhas de dados — só cabeçalho

            for col in headers:
                col = col.strip()
                if not col:
                    continue
                example_val = str(example_row.get(col, "")).strip()[:50]
                variables.append({"nome": col, "exemplo": example_val})

        return variables

    def as_text(self) -> str:
        """
        Serializa o Dicionário de Dados como texto estruturado para o prompt.
        Formato: legível pelo LLM e compacto.
        """
        lines: list[str] = []
        for arquivo, variables in self._data.items():
            lines.append(f"=== Arquivo: {arquivo} ===")
            for v in variables:
                example_part = f' (ex: "{v["exemplo"]}")' if v["exemplo"] else ""
                lines.append(f"  - {v['nome']}{example_part}")
        return "\n".join(lines)

    @property
    def all_variable_names(self) -> list[str]:
        """Lista plana de todos os nomes de variáveis disponíveis."""
        names: list[str] = []
        for variables in self._data.values():
            names.extend(v["nome"] for v in variables)
        return names

    @property
    def total_variables(self) -> int:
        return len(self.all_variable_names)


# ---------------------------------------------------------------------------
# Recuperador de Gaps (ChromaDB)
# ---------------------------------------------------------------------------

class GapRetriever:
    """Consulta o ChromaDB com múltiplas queries de gap e deduplica os resultados."""

    def __init__(self, vectorstore_dir: Path, collection_name: str, embedding_model: str):
        client = chromadb.PersistentClient(
            path=str(vectorstore_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        try:
            self._collection = client.get_collection(name=collection_name)
        except Exception as exc:
            raise RuntimeError(
                f"Coleção '{collection_name}' não encontrada em '{vectorstore_dir}'. "
                "Execute o Módulo 1 (ingestor.py) antes de usar o Motor de Ideação."
            ) from exc

        logger.info(
            "Coleção '%s' carregada. Total de chunks: %d",
            collection_name,
            self._collection.count(),
        )

        logger.info("Carregando modelo de embeddings '%s' para consulta...", embedding_model)
        self._embedder = SentenceTransformer(embedding_model)

    def retrieve(
        self,
        queries: list[str],
        n_results: int,
        keywords_exclude: list[str] | None = None,
        keywords_boost: list[str] | None = None,
        boost_factor: float = 0.85,
    ) -> list[dict]:
        """
        Executa múltiplas queries e retorna chunks únicos ordenados por relevância.

        Aplica pós-processamento:
        - keywords_exclude: descarta chunks que contenham qualquer termo da lista.
        - keywords_boost: reduz a distância de chunks que contenham qualquer termo,
          subindo-os no ranking.

        Retorna lista de dicts: {text, source, page, distance}
        """
        exclude_lower = [k.lower() for k in (keywords_exclude or [])]
        boost_lower = [k.lower() for k in (keywords_boost or [])]

        seen_ids: set[str] = set()
        results: list[dict] = []

        for query in queries:
            query_embedding = self._embedder.encode(query, convert_to_numpy=True).tolist()

            try:
                response = self._collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(n_results, self._collection.count()),
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Falha na query '%s': %s. Pulando.", query, exc)
                continue

            docs = response.get("documents", [[]])[0]
            metas = response.get("metadatas", [[]])[0]
            distances = response.get("distances", [[]])[0]

            for doc, meta, dist in zip(docs, metas, distances):
                # ID de deduplicação: fonte + página + início do texto
                dedup_key = f"{meta.get('source', '')}::p{meta.get('page', '')}::{doc[:80]}"
                if dedup_key in seen_ids:
                    continue

                doc_lower = doc.lower()

                # Filtro de exclusão: descarta o chunk inteiro se contiver termo proibido
                if exclude_lower and any(kw in doc_lower for kw in exclude_lower):
                    logger.debug(
                        "Chunk excluído (keyword_exclude): '%s...'", doc[:60]
                    )
                    seen_ids.add(dedup_key)
                    continue

                # Boost: reduz distância para chunks com termos prioritários
                if boost_lower and any(kw in doc_lower for kw in boost_lower):
                    dist = dist * boost_factor
                    logger.debug(
                        "Chunk boosted (keyword_boost): '%s...' → dist=%.4f", doc[:60], dist
                    )

                seen_ids.add(dedup_key)
                results.append({
                    "text": doc,
                    "source": meta.get("source", "desconhecido"),
                    "page": meta.get("page", -1),
                    "distance": dist,
                })

        # Ordena pelo menor distance (mais relevante primeiro)
        results.sort(key=lambda x: x["distance"])

        excluded_count = len(seen_ids) - len(results)
        if excluded_count > 0:
            logger.info("%d chunk(s) descartados pelos filtros de exclusão.", excluded_count)

        return results


# ---------------------------------------------------------------------------
# Filtro de Tokens (Truncamento de Contexto)
# ---------------------------------------------------------------------------

def build_context_block(chunks: list[dict], max_chars: int) -> str:
    """
    Monta o bloco de contexto literário respeitando o limite de caracteres.

    Cada chunk recebe um cabeçalho de origem para rastreabilidade.
    Chunks são adicionados em ordem de relevância até o limite ser atingido.
    """
    lines: list[str] = []
    used_chars = 0

    for i, chunk in enumerate(chunks, start=1):
        header = f"[{i}] Fonte: {chunk['source']} | Pág. {chunk['page'] + 1}"
        block = f"{header}\n{chunk['text']}\n"

        if used_chars + len(block) > max_chars:
            # Insere parcialmente se ainda houver espaço suficiente
            remaining = max_chars - used_chars
            if remaining > 200:
                lines.append(block[:remaining] + "...[truncado]")
            break

        lines.append(block)
        used_chars += len(block)

    logger.info(
        "Contexto montado: %d chunks | %d caracteres (limite: %d).",
        len(lines),
        used_chars,
        max_chars,
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# System Prompt — O Filtro Crítico
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
Você é um assistente de pesquisa científica rigoroso. Sua única função é gerar hipóteses \
de pesquisa inovadoras e testáveis, sujeitas a UMA RESTRIÇÃO ABSOLUTA.

## REGRA DE OURO — FILTRO CRÍTICO (INVIOLÁVEL)
Você possui um "Dicionário de Dados" listando TODAS as variáveis disponíveis ao pesquisador.
- PROIBIDO sugerir qualquer análise, correlação, comparação ou modelagem que exija \
uma variável, métrica, indicador ou dado que NÃO esteja nessa lista.
- Se a lacuna da literatura exige dados ausentes, você DEVE adaptar a hipótese para \
usar APENAS o que existe. Se for impossível adaptar sem perder o sentido científico, \
declare isso explicitamente e justifique.
- Nunca invente variáveis. Nunca sugira "coletar mais dados" como parte da hipótese.

## SUA TAREFA
1. Leia os trechos de literatura científica fornecidos — eles contêm gaps, limitações \
e sugestões de trabalhos futuros.
2. Identifique O gap mais promissor e relevante.
3. Cruze esse gap com o Dicionário de Dados disponível.
4. Gere UMA hipótese de pesquisa original que seja testável com os dados existentes.

## FORMATO DE SAÍDA — OBRIGATÓRIO
Responda EXCLUSIVAMENTE com um JSON válido seguindo exatamente este schema:
{
  "titulo_sugerido": "string",
  "lacuna_literatura": "string",
  "variaveis_utilizadas": ["string", ...],
  "adaptacao_feita": "string",
  "hipotese_testavel": "string"
}
Nenhum texto fora do JSON. Nenhum campo omitido. Nenhuma variável inventada.
"""

USER_PROMPT_TEMPLATE = """\
## DICIONÁRIO DE DADOS DISPONÍVEL
{data_dictionary}

---

## TRECHOS DA LITERATURA CIENTÍFICA (gaps e limitações recuperados)
{context_block}

---

Gere UMA hipótese de pesquisa seguindo o Filtro Crítico e o schema JSON obrigatório.
"""


# ---------------------------------------------------------------------------
# Clientes LLM
# ---------------------------------------------------------------------------

def _call_openai(
    system_prompt: str,
    user_prompt: str,
    model: str,
    api_key: str | None,
) -> str:
    """Chama a API OpenAI com structured output via response_format=json_object."""
    from openai import OpenAI  # importação lazy para não falhar se não instalado

    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.7,
    )
    return response.choices[0].message.content


def _call_ollama(
    system_prompt: str,
    user_prompt: str,
    model: str,
    base_url: str,  # mantido por compatibilidade de assinatura, não usado pela API nativa
) -> str:
    """
    Chama o Ollama via API nativa com `format=schema` (structured output).
    Isso força o modelo a respeitar o schema Pydantic campo a campo,
    muito mais confiável do que o endpoint OpenAI-compatible para modelos locais.
    """
    import ollama

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format=HipoteseCientifica.model_json_schema(),
        options={"temperature": 0.7},
    )
    return response.message.content


# ---------------------------------------------------------------------------
# Motor principal
# ---------------------------------------------------------------------------

def run_ideation(
    config: IdeationConfig | None = None,
    openai_api_key: str | None = None,
) -> HipoteseCientifica:
    """
    Ponto de entrada do Módulo 2.

    Executa o pipeline completo:
    Recuperação → Filtro de Tokens → Geração Restrita → Validação Pydantic

    Retorna um objeto HipoteseCientifica validado.
    Lança exceções com mensagens claras em caso de falha.
    """
    if config is None:
        config = IdeationConfig()

    # 1. Carrega o Dicionário de Dados
    logger.info("Carregando Dicionário de Dados...")
    data_dict = DataDictionary(config.csv_dir)
    logger.info("Dicionário carregado: %d variáveis disponíveis.", data_dict.total_variables)

    # 2. Recupera chunks relevantes do ChromaDB
    logger.info("Recuperando gaps da literatura no ChromaDB...")
    retriever = GapRetriever(
        config.vectorstore_dir,
        config.collection_name,
        config.embedding_model,
    )
    chunks = retriever.retrieve(
        config.gap_queries,
        config.n_retrieval_results,
        keywords_exclude=config.keywords_exclude,
        keywords_boost=config.keywords_boost,
        boost_factor=config.boost_factor,
    )

    if not chunks:
        raise RuntimeError(
            "Nenhum chunk relevante recuperado. "
            "Verifique se o Módulo 1 foi executado e a coleção contém dados."
        )

    logger.info("%d chunks únicos recuperados.", len(chunks))

    # 3. Filtra e monta o bloco de contexto
    context_block = build_context_block(chunks, config.max_context_chars)
    data_dict_text = data_dict.as_text()

    # 4. Monta o prompt base do usuário
    base_user_prompt = USER_PROMPT_TEMPLATE.format(
        data_dictionary=data_dict_text,
        context_block=context_block,
    )

    available = {v.lower() for v in data_dict.all_variable_names}
    available_names = data_dict.all_variable_names

    # 5. Loop de geração com retentativa ao falhar o Filtro Crítico
    last_error: str = ""
    correction_suffix: str = ""

    for attempt in range(1, config.max_retries + 1):
        user_prompt = base_user_prompt + correction_suffix

        logger.info(
            "Enviando prompt ao LLM (backend: %s, tentativa %d/%d)...",
            config.backend.value, attempt, config.max_retries,
        )

        if config.backend == LLMBackend.OPENAI:
            raw_response = _call_openai(
                SYSTEM_PROMPT, user_prompt, config.openai_model, openai_api_key
            )
        elif config.backend == LLMBackend.OLLAMA:
            raw_response = _call_ollama(
                SYSTEM_PROMPT, user_prompt, config.ollama_model, config.ollama_base_url
            )
        else:
            raise ValueError(f"Backend desconhecido: {config.backend}")

        logger.info("Resposta recebida. Validando schema...")

        # 6. Parse e validação Pydantic
        try:
            raw_json = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            last_error = f"JSON inválido: {raw_response[:300]}"
            logger.warning("Tentativa %d — %s. Retentando...", attempt, last_error)
            correction_suffix = (
                f"\n\n---\nERRO NA TENTATIVA ANTERIOR: o JSON retornado era inválido. "
                "Retorne APENAS um JSON válido, sem texto fora das chaves."
            )
            continue

        try:
            hypothesis = HipoteseCientifica(**raw_json)
        except Exception as exc:
            last_error = f"Schema inválido: {exc}"
            logger.warning("Tentativa %d — %s. Retentando...", attempt, last_error)
            correction_suffix = (
                f"\n\n---\nERRO NA TENTATIVA ANTERIOR: o JSON não respeitou o schema. "
                f"Detalhes: {exc}. Siga o schema exatamente."
            )
            continue

        # 7. Filtro Crítico — verifica variáveis contra o dicionário
        unknown_vars = [
            v for v in hypothesis.variaveis_utilizadas
            if v.lower() not in available
        ]

        if not unknown_vars:
            logger.info("Filtro Crítico: APROVADO. Todas as variáveis estão no Dicionário.")
            return hypothesis

        # Variáveis inválidas detectadas — prepara retentativa com correção explícita
        last_error = f"variáveis fora do dicionário: {unknown_vars}"
        logger.warning(
            "Tentativa %d — Filtro Crítico REPROVADO. %s",
            attempt, last_error,
        )
        correction_suffix = (
            f"\n\n---\n"
            f"TENTATIVA ANTERIOR REPROVADA PELO FILTRO CRÍTICO.\n"
            f"Você usou as seguintes variáveis que NÃO EXISTEM no Dicionário de Dados: "
            f"{unknown_vars}.\n"
            f"A lista COMPLETA e ÚNICA de variáveis permitidas é:\n"
            + "\n".join(f"  - {v}" for v in available_names)
            + "\n\nGere a hipótese novamente usando APENAS variáveis dessa lista."
        )

    raise RuntimeError(
        f"Filtro Crítico: hipótese rejeitada após {config.max_retries} tentativas. "
        f"Último erro: {last_error}. "
        "Verifique se os chunks recuperados têm relação com as variáveis do seu CSV."
    )


# ---------------------------------------------------------------------------
# Entrypoint CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="CAGE — Motor Crítico de Ideação (Módulo 2)"
    )
    parser.add_argument(
        "--backend",
        choices=["openai", "ollama"],
        default="openai",
        help="Backend LLM a usar (default: openai)",
    )
    parser.add_argument(
        "--openai-model",
        default="gpt-4o-mini",
        help="Modelo OpenAI (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--ollama-model",
        default="llama3",
        help="Modelo Ollama local (default: llama3)",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434/v1",
        help="URL base do Ollama (default: http://localhost:11434/v1)",
    )
    parser.add_argument(
        "--vectorstore-dir",
        type=Path,
        default=Path("data/vectorstore"),
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=Path("data/csvs"),
    )
    parser.add_argument(
        "--collection",
        default="literatura_cientifica",
    )
    parser.add_argument(
        "--n-results",
        type=int,
        default=8,
        help="Número de chunks recuperados por query (default: 8)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Salvar resultado JSON em arquivo (opcional)",
    )
    args = parser.parse_args()

    cfg = IdeationConfig(
        vectorstore_dir=args.vectorstore_dir,
        csv_dir=args.csv_dir,
        collection_name=args.collection,
        backend=LLMBackend(args.backend),
        openai_model=args.openai_model,
        ollama_model=args.ollama_model,
        ollama_base_url=args.ollama_url,
        n_retrieval_results=args.n_results,
    )

    try:
        hypothesis = run_ideation(cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("FALHA: %s", exc)
        sys.exit(1)

    # Exibe resultado formatado
    result_json = hypothesis.model_dump()
    print("\n" + "═" * 60)
    print("CAGE — HIPÓTESE GERADA")
    print("═" * 60)
    print(json.dumps(result_json, ensure_ascii=False, indent=2))
    print("═" * 60)

    # Salva em arquivo se solicitado
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result_json, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Resultado salvo em: %s", args.output)
