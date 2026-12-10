import os
import streamlit as st
from zhipuai import ZhipuAI
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader # 新增：读取 PDF 的库

# 1. 兼容云端和本地读取 Key
try:
    api_key = st.secrets["ZHIPU_API_KEY"]
except:
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("ZHIPU_API_KEY")

client = ZhipuAI(api_key=api_key)

st.set_page_config(page_title="工人知识助手", page_icon="🤖")
st.title("🤖 工人知识助手 (PDF 解析版)")

# 2. 文本切分函数
def split_text(text, chunk_size=200, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start+chunk_size])
        start += (chunk_size - overlap)
    return chunks

# 3. 初始化本地向量模型
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# 4. 网页交互界面：新增 PDF 上传按钮
uploaded_file = st.file_uploader("请上传你的 PDF 文件（或直接使用默认知识库提问）", type=["pdf"])

if uploaded_file is not None:
    # 如果上传了 PDF，就读取 PDF
    st.info(f"已加载文件：{uploaded_file.name}")
    pdf_reader = PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        # 提取每一页的文字
        extracted_text = page.extract_text()
        if extracted_text:
            text += extracted_text + "\n"
else:
    # 如果没传 PDF，还是读取默认的 note.txt
    with open("note.txt", "r", encoding="utf-8") as f:
        text = f.read()

# 5. 文本切分与建库
@st.cache_resource(show_spinner=False)
def init_chroma_db(text_content):
    model = load_embedding_model()
    chroma_client = chromadb.Client()
    # 每次重新建一个集合，防止冲突
    collection = chroma_client.create_collection(name="worker_manual")
    
    chunks = split_text(text_content)
    
    if len(chunks) == 0:
        return None, model
        
    with st.spinner("正在使用本地模型将文档存入向量数据库..."):
        embeddings = model.encode(chunks).tolist()
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[str(i) for i in range(len(chunks))]
        )
    return collection, model

# 只有有文本才建库
if text.strip():
    collection, local_model = init_chroma_db(text)
    
    # 6. 提问区
    question = st.text_input("请输入你的问题：")
    
    if question:
        with st.spinner("正在资料库中搜索相关段落..."):
            q_embedding = local_model.encode([question]).tolist()[0]
            results = collection.query(
                query_embeddings=[q_embedding],
                n_results=3 # 多找一段，信息更全
            )
            
            retrieved_chunks = results['documents'][0]
            context = "\n\n".join(retrieved_chunks)
            
            with st.expander("查看 AI 检索到的参考资料"):
                st.write(context)
                
        with st.spinner("AI 正在思考中..."):
            prompt = f"根据以下资料片段回答问题。如果资料中没有答案，请说不知道。\n资料：\n{context}\n问题：{question}"
            response = client.chat.completions.create(
                model="glm-4-flash",
                messages=[{"role": "user", "content": prompt}],
            )
            st.success("AI 回答：")
            st.write(response.choices[0].message.content)
