import os
import streamlit as st
from zhipuai import ZhipuAI
import chromadb
from sentence_transformers import SentenceTransformer

# 1. 兼容云端和本地读取 Key
try:
    api_key = st.secrets["ZHIPU_API_KEY"]
except:
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("ZHIPU_API_KEY")

client = ZhipuAI(api_key=api_key)

st.set_page_config(page_title="工人知识助手", page_icon="🤖")
st.title("🤖 工人知识助手 (本地向量化版)")

# 2. 文本切分函数
def split_text(text, chunk_size=200, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start+chunk_size])
        start += (chunk_size - overlap)
    return chunks

# 3. 初始化本地向量模型（免费、开源）
@st.cache_resource
def load_embedding_model():
    # 这是一个支持中文的轻量级模型，第一次运行会自动下载
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# 4. 初始化数据库和文档
@st.cache_resource
def init_chroma_db():
    # 加载本地模型
    model = load_embedding_model()
    
    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name="worker_manual")
    
    with open("note.txt", "r", encoding="utf-8") as f:
        text = f.read()
    chunks = split_text(text)
    
    with st.spinner("正在使用本地模型将文档存入向量数据库..."):
        # 用本地模型把文本变成向量，完全免费，不限制频率！
        embeddings = model.encode(chunks).tolist()
        
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[str(i) for i in range(len(chunks))]
        )
    return collection, model

# 初始化数据库和模型
collection, local_model = init_chroma_db()

# 5. 网页交互界面
question = st.text_input("请输入你的问题：")

if question:
    with st.spinner("正在资料库中搜索相关段落..."):
        # 用本地模型把“问题”变成向量
        q_embedding = local_model.encode([question]).tolist()[0]
        
        # 去数据库里找最相关的 2 段话
        results = collection.query(
            query_embeddings=[q_embedding],
            n_results=2
        )
        
        retrieved_chunks = results['documents'][0]
        context = "\n\n".join(retrieved_chunks)
        
        with st.expander("查看 AI 检索到的参考资料"):
            st.write(context)
            
    with st.spinner("AI 正在思考中..."):
        # 对话依然使用免费的 glm-4-flash
        prompt = f"根据以下资料片段回答问题。如果资料中没有答案，请说不知道。\n资料：\n{context}\n问题：{question}"
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[{"role": "user", "content": prompt}],
        )
        st.success("AI 回答：")
        st.write(response.choices[0].message.content)