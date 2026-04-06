"""
CAGE - Módulo 1: Ingestor de Literatura
========================================
Responsabilidade: Ler PDFs científicos, extrair texto, realizar chunking
e persistir os chunks como vetores no ChromaDB local.

Dependências: pymupdf, chromadb, sentence-transformers
"""

import logging
import re
import hashlib
from pathlib import Path
from dataclasses import dataclass, field

import fitz  # PyMuPDF
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuração de logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cage.ingestor")


# ---------------------------------------------------------------------------
# Configurações centralizadas
# ---------------------------------------------------------------------------
@dataclass
class IngestorConfig:
    # Diretório com os PDFs de entrada
    pdf_dir: Path = Path("data/pdfs")

    # Diretório com os arquivos CSV (banco de dados)
    csv_dir: Path = Path("data/csvs")

    # Diretório onde o ChromaDB vai persistir os dados
    vectorstore_dir: Path = Path("data/vectorstore")

    # Nome da coleção dentro do ChromaDB
    collection_name: str = "literatura_cientifica"

    # Modelo de embeddings local (CPU-friendly)
    embedding_model: str = "all-MiniLM-L6-v2"

    # Tamanho alvo de cada chunk em caracteres
    chunk_size: int = 1000

    # Sobreposição entre chunks consecutivos (preserva contexto nas bordas)
    chunk_overlap: int = 150

    # Número mínimo de caracteres para um chunk ser considerado válido
    min_chunk_length: int = 100


# ---------------------------------------------------------------------------
# Extração de texto via PyMuPDF
# ---------------------------------------------------------------------------

def extract_text_from_pdf(pdf_path: Path) -> list[dict]:
    """
    Extrai texto de um PDF página a página, preservando o fluxo lógico.

    Retorna uma lista de dicionários com:
        - page_num: número da página (base-0)
        - text: texto limpo da página

    Lança exceções específicas para facilitar o diagnóstico.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF não encontrado: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Arquivo não é um PDF: {pdf_path.name}")

    pages: list[dict] = []

    try:
        doc = fitz.open(str(pdf_path))
    except fitz.FileDataError as exc:
        raise RuntimeError(f"Arquivo corrompido ou protegido: {pdf_path.name}") from exc

    try:
        if doc.is_encrypted:
            raise RuntimeError(
                f"PDF protegido por senha — não é possível extrair texto: {pdf_path.name}"
            )

        logger.info("Lendo '%s' (%d páginas)...", pdf_path.name, len(doc))

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)

            # Extrai texto respeitando a ordem de leitura (blocos → linhas → spans)
            raw_text = page.get_text("text")

            cleaned = _clean_text(raw_text)
            if cleaned:
                pages.append({"page_num": page_num, "text": cleaned})

    finally:
        doc.close()

    if not pages:
        logger.warning("Nenhum texto extraível encontrado em '%s'.", pdf_path.name)

    return pages


def _clean_text(raw: str) -> str:
    """Remove artefatos comuns de PDFs científicos sem destruir o conteúdo."""
    # Substitui quebras de linha internas de parágrafo por espaço
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", raw)
    # Colapsa múltiplas linhas em branco em uma única
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove hifenização de palavras quebradas na linha (ex: "re-\nsearch" → "research")
    text = re.sub(r"-\s*\n\s*", "", text)
    # Remove espaços redundantes
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Divide o texto em chunks de tamanho aproximado, com sobreposição.

    Estratégia: divide nos limites de parágrafos/frases para não cortar
    o raciocínio no meio. Fallback para divisão por caractere se necessário.
    """
    # Separa em parágrafos primeiro (preserva blocos lógicos)
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

    chunks: list[str] = []
    current_chunk = ""

    for para in paragraphs:
        # Se o parágrafo sozinho já ultrapassa o limite, subdivide por sentenças
        if len(para) > chunk_size:
            sub_chunks = _split_by_sentence(para, chunk_size, chunk_overlap)
            for sc in sub_chunks:
                chunks.append(sc)
            current_chunk = ""
            continue

        # Verifica se adicionar o parágrafo estoura o chunk atual
        candidate = (current_chunk + "\n\n" + para).strip() if current_chunk else para

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)
            # Inicia novo chunk com overlap do final do chunk anterior
            overlap_text = _get_overlap(current_chunk, chunk_overlap)
            current_chunk = (overlap_text + "\n\n" + para).strip() if overlap_text else para

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def _split_by_sentence(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Fallback: divide parágrafos longos por sentenças."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        candidate = (current + " " + sentence).strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            overlap_text = _get_overlap(current, chunk_overlap)
            current = (overlap_text + " " + sentence).strip() if overlap_text else sentence

    if current:
        chunks.append(current)

    return chunks


def _get_overlap(text: str, overlap_size: int) -> str:
    """Retorna os últimos `overlap_size` caracteres do texto, no limite de palavra."""
    if not text or overlap_size <= 0:
        return ""
    tail = text[-overlap_size:]
    # Avança até o primeiro espaço para não cortar palavra no meio
    first_space = tail.find(" ")
    return tail[first_space + 1 :] if first_space != -1 else tail


# ---------------------------------------------------------------------------
# Embedding — wrapper sobre SentenceTransformer
# ---------------------------------------------------------------------------

class LocalEmbedder:
    """Encapsula o modelo de embeddings local para reutilização entre chamadas."""

    def __init__(self, model_name: str):
        logger.info("Carregando modelo de embeddings '%s'...", model_name)
        self._model = SentenceTransformer(model_name)
        logger.info("Modelo carregado.")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Gera embeddings para uma lista de textos. Retorna lista de vetores float."""
        vectors = self._model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return vectors.tolist()


# ---------------------------------------------------------------------------
# Persistência no ChromaDB
# ---------------------------------------------------------------------------

class VectorStore:
    """Gerencia a coleção ChromaDB local."""

    def __init__(self, vectorstore_dir: Path, collection_name: str):
        vectorstore_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=str(vectorstore_dir),
            settings=Settings(anonymized_telemetry=False),
        )

        # get_or_create garante idempotência: rodar o ingestor duas vezes
        # não duplica dados (checamos pelo ID do chunk)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # distância cosseno para texto
        )
        logger.info(
            "Coleção '%s' pronta. Chunks existentes: %d",
            collection_name,
            self._collection.count(),
        )

    def upsert_chunks(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
        ids: list[str],
    ) -> int:
        """
        Insere ou atualiza chunks na coleção.
        Retorna a quantidade de chunks efetivamente adicionados.
        """
        if not chunks:
            return 0

        # ChromaDB aceita upsert em lotes — dividimos em lotes de 500
        # para evitar problemas de memória com coleções grandes
        batch_size = 500
        total_upserted = 0

        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i : i + batch_size]
            batch_embeddings = embeddings[i : i + batch_size]
            batch_metadatas = metadatas[i : i + batch_size]
            batch_ids = ids[i : i + batch_size]

            self._collection.upsert(
                documents=batch_chunks,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas,
                ids=batch_ids,
            )
            total_upserted += len(batch_chunks)
            logger.debug("Lote %d-%d inserido.", i, i + len(batch_chunks))

        return total_upserted

    @property
    def total_chunks(self) -> int:
        return self._collection.count()


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def _make_chunk_id(pdf_name: str, page_num: int, chunk_index: int, text: str) -> str:
    """
    Gera um ID determinístico e único para cada chunk.
    Usar hash do conteúdo + localização garante idempotência no upsert.
    """
    raw = f"{pdf_name}::p{page_num}::c{chunk_index}::{text[:50]}"
    return hashlib.md5(raw.encode()).hexdigest()


def run_ingestion(config: IngestorConfig | None = None) -> None:
    """
    Ponto de entrada do Módulo 1.

    Percorre todos os PDFs em `config.pdf_dir`, extrai, chunka, vetoriza
    e persiste no ChromaDB.
    """
    if config is None:
        config = IngestorConfig()

    # --- Validação de diretório ---
    pdf_dir = config.pdf_dir
    if not pdf_dir.exists():
        raise FileNotFoundError(
            f"Diretório de PDFs não encontrado: '{pdf_dir}'. "
            "Crie o diretório e adicione seus artigos científicos."
        )

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning("Nenhum arquivo .pdf encontrado em '%s'. Encerrando.", pdf_dir)
        return

    logger.info("PDFs encontrados: %d", len(pdf_files))

    # --- Inicializa componentes (carrega modelo uma única vez) ---
    embedder = LocalEmbedder(config.embedding_model)
    store = VectorStore(config.vectorstore_dir, config.collection_name)

    total_chunks_added = 0
    failed_pdfs: list[str] = []

    for pdf_path in pdf_files:
        logger.info("── Processando: %s", pdf_path.name)

        # 1. Extração
        try:
            pages = extract_text_from_pdf(pdf_path)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            logger.error("ERRO ao extrair '%s': %s", pdf_path.name, exc)
            failed_pdfs.append(pdf_path.name)
            continue

        if not pages:
            logger.warning("'%s' sem texto extraível. Pulando.", pdf_path.name)
            failed_pdfs.append(pdf_path.name)
            continue

        # 2. Chunking — processa por página para manter metadados de localização
        all_chunks: list[str] = []
        all_metadatas: list[dict] = []
        all_ids: list[str] = []

        for page_data in pages:
            page_num = page_data["page_num"]
            page_text = page_data["text"]

            page_chunks = chunk_text(page_text, config.chunk_size, config.chunk_overlap)

            for chunk_idx, chunk in enumerate(page_chunks):
                if len(chunk) < config.min_chunk_length:
                    continue  # descarta chunks muito curtos (cabeçalhos, rodapés, etc.)

                chunk_id = _make_chunk_id(pdf_path.name, page_num, chunk_idx, chunk)

                all_chunks.append(chunk)
                all_metadatas.append(
                    {
                        "source": pdf_path.name,
                        "page": page_num,
                        "chunk_index": chunk_idx,
                    }
                )
                all_ids.append(chunk_id)

        if not all_chunks:
            logger.warning("'%s' não gerou chunks válidos após filtragem.", pdf_path.name)
            failed_pdfs.append(pdf_path.name)
            continue

        # 3. Embedding em lote (mais eficiente que individual)
        logger.info("  Gerando embeddings para %d chunks...", len(all_chunks))
        try:
            embeddings = embedder.embed(all_chunks)
        except Exception as exc:  # noqa: BLE001
            logger.error("ERRO ao gerar embeddings para '%s': %s", pdf_path.name, exc)
            failed_pdfs.append(pdf_path.name)
            continue

        # 4. Persistência
        added = store.upsert_chunks(all_chunks, embeddings, all_metadatas, all_ids)
        total_chunks_added += added
        logger.info("  %d chunks persistidos com sucesso.", added)

    # --- Relatório final ---
    logger.info("═" * 60)
    logger.info("INGESTÃO CONCLUÍDA")
    logger.info("  Chunks adicionados nesta execução : %d", total_chunks_added)
    logger.info("  Total na coleção (acumulado)      : %d", store.total_chunks)
    if failed_pdfs:
        logger.warning("  PDFs com falha (%d): %s", len(failed_pdfs), ", ".join(failed_pdfs))
    logger.info("═" * 60)


# ---------------------------------------------------------------------------
# Entrypoint CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="CAGE — Ingestor de Literatura Científica (Módulo 1)"
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path("data/pdfs"),
        help="Diretório contendo os arquivos PDF (default: data/pdfs)",
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=Path("data/csvs"),
        help="Diretório contendo os arquivos CSV (default: data/csvs)",
    )
    parser.add_argument(
        "--vectorstore-dir",
        type=Path,
        default=Path("data/vectorstore"),
        help="Diretório de persistência do ChromaDB (default: data/vectorstore)",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="literatura_cientifica",
        help="Nome da coleção no ChromaDB (default: literatura_cientifica)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Tamanho máximo de cada chunk em caracteres (default: 1000)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=150,
        help="Sobreposição entre chunks em caracteres (default: 150)",
    )
    args = parser.parse_args()

    cfg = IngestorConfig(
        pdf_dir=args.pdf_dir,
        csv_dir=args.csv_dir,
        vectorstore_dir=args.vectorstore_dir,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    run_ingestion(cfg)
