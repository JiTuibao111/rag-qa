"""LangChain 版本的最小 RAG 演示（可选 Day 5）。"""
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import (
    BASE_DIR, CHAT_API_KEY, CHAT_BASE_URL, CHAT_MODEL,
    EMBED_API_KEY, EMBED_BASE_URL, EMBED_MODEL,
    CHROMA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K,
)

LC_COLLECTION = "rag_docs_lc"

embeddings = OpenAIEmbeddings(
    model=EMBED_MODEL,
    api_key=EMBED_API_KEY,
    base_url=EMBED_BASE_URL,
    check_embedding_ctx_length=False,
)
vectorstore = Chroma(
    collection_name=LC_COLLECTION,
    persist_directory=str(CHROMA_DIR),
    embedding_function=embeddings,
    collection_metadata={"hnsw:space": "cosine"},
)


def build_store():
    try:
        vectorstore.delete_collection()
    except Exception:
        pass

    store = Chroma(
        collection_name=LC_COLLECTION,
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    sample_dir = BASE_DIR / "data" / "samples"
    for path in sorted(sample_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        docs = splitter.create_documents([text], metadatas=[{"filename": path.name}])
        store.add_documents(docs)
        print(f"{path.name}: {len(docs)} chunks")
    return store


def build_chain(store):
    retriever = store.as_retriever(search_kwargs={"k": TOP_K})
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是一个严谨的企业知识库问答助手。只能根据资料回答；"
            '资料中没有答案就回答"资料中没有相关信息，无法回答。"，'
            "回答用 [资料n] 标注来源。",
        ),
        ("human", "【资料】\n{context}\n\n【问题】\n{question}"),
    ])
    llm = ChatOpenAI(
        model=CHAT_MODEL,
        api_key=CHAT_API_KEY,
        base_url=CHAT_BASE_URL,
        temperature=0.1,
    )

    def format_docs(docs):
        return "\n\n".join(f"[资料{i + 1}] {d.page_content}" for i, d in enumerate(docs))

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


if __name__ == "__main__":
    store = build_store()
    chain = build_chain(store)
    while True:
        q = input("\n问题（回车退出）：").strip()
        if not q:
            break
        print(chain.invoke(q))