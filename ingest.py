from app import rag
from app.config import BASE_DIR


def main() -> None:
    sample_dir = BASE_DIR / "data" / "samples"
    files = sorted(
        p for p in sample_dir.glob("*") if p.suffix.lower() in {".txt", ".md"}
    )
    if not files:
        print(f"没有找到文档，请把 txt/md 文件放进：{sample_dir}")
        return

    print("清空旧数据...")
    rag.clear_collection()
    for path in files:
        text = path.read_text(encoding="utf-8")
        count = rag.ingest_text(path.name, text)
        print(f"已导入 {path.name}：{count} 个片段")
    print("知识库片段总数：", rag.collection_count())


if __name__ == "__main__":
    main()