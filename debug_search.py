from app import rag

question = input("要检索的问题：").strip()
for i, c in enumerate(rag.search(question), 1):
    print(f"\n--- 候选 {i}，score={c['score']:.3f} ---")
    print(c["text"][:150])