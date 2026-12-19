from app import rag


def main() -> None:
    question = input("请输入问题：").strip()
    if not question:
        return
    result = rag.answer_question(question)
    print("\n===== 回答 =====")
    print(result["answer"])
    print("\n===== 引用来源 =====")
    for s in result["sources"]:
        print(
            f"[资料{s['index']}] {s['filename']} 第 {s['chunk_index']} 段 "
            f"(score={s['score']})"
        )


if __name__ == "__main__":
    main()