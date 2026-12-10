import os
import streamlit as st
from zhipuai import ZhipuAI
import chromadb # 引入向量数据库

# 兼容云端和本地读取 Key
try:
    api_key = st.secrets["ZHIPU_API_KEY"]
except:
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("ZHIPU_API_KEY")

client = ZhipuAI(api_key=api_key)

st.set_page_config(page_title="工人知识助手", page_icon="🤖")
st.title("🤖 工人知识助手 (RAG 进阶版)")

# 1. 文本切分函数（沿用刚才的）
def split_text(text, chunk_size=200, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start+chunk_size])
        start += (chunk_size - overlap)
    return chunks

# 2. 核心：初始化向量数据库（使用缓存，避免每次刷新网页都重新建库）
@st.cache_resource
def init_chroma_db():
    # 创建一个内存中的数据库
    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name="worker_manual")
    
    # 读取文件并切分
    with open("note.txt", "r", encoding="utf-8") as f:
        text = f.read()
    chunks = split_text(text)
    
    # 把切好的块，变成“向量”存入数据库
    with st.spinner("正在把文档存入向量数据库，请稍候..."):
        # 智谱有专门的 Embedding API 用来把文字变成向量
        response = client.embeddings.create(
            model="embedding-3",
            input=chunks
        )
        # 提取所有的向量
        embeddings = [item.embedding for item in response.data]
        
        # 存入数据库
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[str(i) for i in range(len(chunks))]
        )
    return collection

# 初始化数据库
collection = init_chroma_db()

question = st.text_input("请输入你的问题：")

if question:
    with st.spinner("正在资料库中搜索相关段落..."):
        # 3. 检索：把用户的问题也变成向量
        q_response = client.embeddings.create(
            model="embedding-3",
            input=[question]
        )
        q_embedding = q_response.data[0].embedding
        
        # 去数据库里找最相关的 2 段话
        results = collection.query(
            query_embeddings=[q_embedding],
            n_results=2 # 只拿最相关的两段
        )
        
        # 提取找到的段落
        retrieved_chunks = results['documents'][0]
        context = "\n\n".join(retrieved_chunks)
        
        # 可以在网页上显示一下它到底搜到了什么（面试时这招很加分）
        with st.expander("查看 AI 检索到的参考资料"):
            st.write(context)
            
    with st.spinner("AI 正在思考中..."):
        # 4. 生成：只把找到的相关段落发给大模型
        prompt = f"根据以下资料片段回答问题。如果资料中没有答案，请说不知道。\n资料：\n{context}\n问题：{question}"
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[{"role": "user", "content": prompt}],
        )
        st.success("AI 回答：")
        st.write(response.choices[0].message.content)