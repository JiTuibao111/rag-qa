"""Day 2 冒烟测试：确认聊天模型和向量模型都能调通。"""
from openai import OpenAI

from app.config import (
    CHAT_API_KEY, CHAT_BASE_URL, CHAT_MODEL,
    EMBED_API_KEY, EMBED_BASE_URL, EMBED_MODEL,
)

chat = OpenAI(api_key=CHAT_API_KEY, base_url=CHAT_BASE_URL)
resp = chat.chat.completions.create(
    model=CHAT_MODEL,
    messages=[{"role": "user", "content": "请用一句话介绍你自己。"}],
)
print("Chat OK：", resp.choices[0].message.content)

embed = OpenAI(api_key=EMBED_API_KEY, base_url=EMBED_BASE_URL)
vec = embed.embeddings.create(model=EMBED_MODEL, input=["你好，世界"]).data[0].embedding
print("Embedding OK，维度：", len(vec))