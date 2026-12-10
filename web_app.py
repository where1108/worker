import os
import time
import streamlit as st
from zhipuai import ZhipuAI
import chromadb

# 1. 兼容云端和本地读取 Key
try:
    api_key = st.secrets["ZHIPU_API_KEY"]
except:
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("ZHIPU_API_KEY")

client = ZhipuAI(api_key=api_key)

st.set_page_config(page_title="工人知识助手", page_icon="🤖")
st.title("🤖 工人知识助手 (RAG 进阶版)")

# 2. 文本切分函数
def split_text(text, chunk_size=200, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start+chunk_size])
        start += (chunk_size - overlap)
    return chunks

# 3. 核心：初始化向量数据库（使用缓存，避免每次刷新网页都重新建库）
@st.cache_resource
def init_chroma_db():
    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name="worker_manual")
    
    # 读取文件并切分
    with open("note.txt", "r", encoding="utf-8") as f:
        text = f.read()
    chunks = split_text(text)
    
    with st.spinner("正在把文档存入向量数据库（分批处理中）..."):
        embeddings = []
        batch_size = 16  # 每次只发 16 条，避免触发接口限流
        
        for i in range(0, len(chunks), batch_size):
            batch_texts = chunks[i : i + batch_size]
            
            try:
                # 请求当前这一批的向量
                response = client.embeddings.create(
                    model="embedding-3",
                    input=batch_texts
                )
                batch_embeddings = [item.embedding for item in response.data]
                embeddings.extend(batch_embeddings)
                
                # 稍微停顿一下（1秒），给服务器喘口气，稳过限流
                time.sleep(1)
                
            except Exception as e:
                st.error(f"分批处理中遇到错误：{e}")
                raise e
        
        # 所有批次处理完后，统一存入 ChromaDB
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[str(i) for i in range(len(chunks))]
        )
        
    return collection

# 初始化数据库
collection = init_chroma_db()

# 4. 网页交互界面
question = st.text_input("请输入你的问题：")

if question:
    with st.spinner("正在资料库中搜索相关段落..."):
        # 把用户的问题也变成向量
        q_response = client.embeddings.create(
            model="embedding-3",
            input=[question]
        )
        q_embedding = q_response.data[0].embedding
        
        # 去数据库里找最相关的 2 段话
        results = collection.query(
            query_embeddings=[q_embedding],
            n_results=2
        )
        
        # 提取找到的段落
        retrieved_chunks = results['documents'][0]
        context = "\n\n".join(retrieved_chunks)
        
        # 在网页上展示搜索到的参考资料（面试加分项）
        with st.expander("查看 AI 检索到的参考资料"):
            st.write(context)
            
    with st.spinner("AI 正在思考中..."):
        # 5. 生成：只把找到的相关段落发给大模型
        prompt = f"根据以下资料片段回答问题。如果资料中没有答案，请说不知道。\n资料：\n{context}\n问题：{question}"
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[{"role": "user", "content": prompt}],
        )
        st.success("AI 回答：")
        st.write(response.choices[0].message.content)