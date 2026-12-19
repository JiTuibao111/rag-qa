"""RAG 核心逻辑：解析、切分、向量化、入库、检索、重排、生成。"""
import io
import re
import uuid
from pathlib import Path

import chromadb
import requests
from openai import OpenAI

from app.config import (
    CHAT_API_KEY,
    CHAT_BASE_URL,
    CHAT_MODEL,
    EMBED_API_KEY,
    EMBED_BASE_URL,
    EMBED_MODEL,
    RERANK_API_KEY,
    RERANK_BASE_URL,
    RERANK_MODEL,
    CHROMA_DIR,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    USE_RERANK,
)


def _check_env() -> None:
    missing = []
    if not CHAT_API_KEY:
        missing.append("CHAT_API_KEY")
    if not EMBED_API_KEY:
        missing.append("EMBED_API_KEY")
    if USE_RERANK and not RERANK_API_KEY:
        missing.append("RERANK_API_KEY")
    if missing:
        raise RuntimeError(
            "缺少 .env 配置：" + "、".join(missing) + "。请参考 .env.example 填写后再运行。"
        )


_check_env()

_chat_client = OpenAI(api_key=CHAT_API_KEY, base_url=CHAT_BASE_URL)
_embed_client = OpenAI(api_key=EMBED_API_KEY, base_url=EMBED_BASE_URL)

_chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = _chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


# ---------- 1. 切分 ----------
def split_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    chunk_size = chunk_size or CHUNK_SIZE
    overlap = CHUNK_OVERLAP if overlap is None else overlap
    if overlap >= chunk_size:
        overlap = chunk_size // 4

    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    chunks: list[str] = []
    current = ""
    for block in blocks:
        if len(current) + len(block) + 1 <= chunk_size:
            current = f"{current}\n{block}".strip()
            continue
        if current:
            chunks.append(current)
        while len(block) > chunk_size:
            chunks.append(block[:chunk_size])
            block = block[chunk_size - overlap:]
        current = block
    if current:
        chunks.append(current)
    return chunks


# ---------- 2. 向量化 ----------
def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    resp = _embed_client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in resp.data]


# ---------- 3. 解析文件 ----------
def parse_file(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md"}:
        return content.decode("utf-8", errors="ignore")
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(content))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        from docx import Document
        document = Document(io.BytesIO(content))
        return "\n".join(p.text for p in document.paragraphs)
    raise ValueError(f"不支持的文件类型：{suffix}（支持 txt/md/pdf/docx）")


# ---------- 4. 入库 ----------
def ingest_text(filename: str, text: str, doc_id: str | None = None) -> int:
    chunks = split_text(text)
    if not chunks:
        return 0
    embeddings = embed_texts(chunks)
    doc_id = doc_id or uuid.uuid4().hex
    ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
    metadatas = [
        {"doc_id": doc_id, "filename": filename, "chunk_index": i}
        for i in range(len(chunks))
    ]
    collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
    return len(chunks)


def clear_collection() -> None:
    global collection
    _chroma_client.delete_collection(COLLECTION_NAME)
    collection = _chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def collection_count() -> int:
    return collection.count()


def list_documents() -> list[dict]:
    data = collection.get(include=["metadatas"])
    seen: dict[str, dict] = {}
    for meta in data.get("metadatas") or []:
        if not meta:
            continue
        key = meta.get("doc_id") or meta.get("filename") or "unknown"
        seen[key] = {"doc_id": key, "filename": meta.get("filename", "")}
    return list(seen.values())


# ---------- 5. 检索 + 重排 ----------
def _rerank(question: str, candidates: list[dict], top_n: int) -> list[dict]:
    resp = requests.post(
        f"{RERANK_BASE_URL.rstrip('/')}/rerank",
        headers={"Authorization": f"Bearer {RERANK_API_KEY}"},
        json={
            "model": RERANK_MODEL,
            "query": question,
            "documents": [c["text"] for c in candidates],
            "top_n": top_n,
        },
        timeout=60,
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    ordered: list[dict] = []
    for item in results:
        idx = item.get("index")
        if idx is None or idx >= len(candidates):
            continue
        candidate = dict(candidates[idx])
        candidate["rerank_score"] = item.get("relevance_score")
        ordered.append(candidate)
    return ordered


def search(question: str, top_k: int | None = None, use_rerank: bool | None = None) -> list[dict]:
    top_k = top_k or TOP_K
    use_rerank = USE_RERANK if use_rerank is None else use_rerank
    total = collection.count()
    if total == 0:
        return []

    fetch_k = min(total, top_k * 3 if use_rerank else top_k)
    query_embedding = embed_texts([question])[0]
    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=fetch_k,
        include=["documents", "metadatas", "distances"],
    )
    candidates: list[dict] = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        candidates.append(
            {
                "text": doc,
                "metadata": meta or {},
                "distance": dist,
                "score": 1 - dist,
            }
        )
    if use_rerank and len(candidates) > top_k:
        candidates = _rerank(question, candidates, top_k)
    return candidates[:top_k]


# ---------- 6. 生成回答 ----------
SYSTEM_PROMPT = """你是一个严谨的企业知识库问答助手。
规则：
1. 只能根据【资料】回答，不要使用资料以外的知识。
2. 回答时用 [资料1]、[资料2] 标注来源。
3. 如果资料中没有答案，请回答：资料中没有相关信息，无法回答。
4. 用中文，简洁，分点。"""


def _format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[资料{i + 1}] {c['text']}" for i, c in enumerate(chunks))


def answer_question(
    question: str,
    top_k: int | None = None,
    use_rerank: bool | None = None,
    chunks: list[dict] | None = None,
) -> dict:
    if chunks is None:
        chunks = search(question, top_k=top_k, use_rerank=use_rerank)
    if not chunks:
        return {"answer": "知识库里还没有资料，请先导入或上传文档。", "sources": []}

    resp = _chat_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"【资料】\n{_format_context(chunks)}\n\n【问题】\n{question}",
            },
        ],
        temperature=0.1,
    )
    answer = resp.choices[0].message.content or ""

    sources = []
    for i, c in enumerate(chunks):
        raw_score = c.get("rerank_score")
        if raw_score is None:
            raw_score = c.get("score", 0.0)
        sources.append(
            {
                "index": i + 1,
                "filename": c["metadata"].get("filename", ""),
                "chunk_index": c["metadata"].get("chunk_index", -1),
                "score": round(float(raw_score or 0.0), 4),
                "preview": c["text"][:200],
            }
        )
    return {"answer": answer, "sources": sources}