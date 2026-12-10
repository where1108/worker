import os
import glob
import streamlit as st
from zhipuai import ZhipuAI
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# 1. 兼容云端和本地读取 Key
try:
    api_key = st.secrets["ZHIPU_API_KEY"]
except:
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("ZHIPU_API_KEY")

client = ZhipuAI(api_key=api_key)

st.set_page_config(page_title="企业知识库助手", page_icon="🤖")
st.title("🤖 企业知识库助手 (多 PDF 解析版)")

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

# ================= 关键修改：自动读取所有 PDF =================
@st.cache_resource(show_spinner=False)
def init_chroma_db():
    model = load_embedding_model()
    
    # 初始化持久化数据库（解决之前的报错）
    chroma_client = chromadb.PersistentClient(
        path="./chroma_db",
        settings=Settings(allow_reset=True)
    )
    collection = chroma_client.get_or_create_collection(name="worker_manual")
    
    # 查找当前目录下所有的 pdf 文件
    pdf_files = glob.glob("*.pdf")
    
    if not pdf_files:
        st.warning("当前仓库没有找到任何 PDF 文件，请确认文件已上传。")
        return None, model

    total_text = ""
    # 遍历所有 PDF 提取文字
    with st.spinner(f"正在提取 {len(pdf_files)} 个 PDF 文件的内容..."):
        for file_name in pdf_files:
            try:
                pdf_reader = PdfReader(file_name)
                for page in pdf_reader.pages:
                    extracted_text = page.extract_text()
                    if extracted_text:
                        total_text += extracted_text + "\n"
            except Exception as e:
                st.error(f"读取 {file_name} 时出错：{e}")

    chunks = split_text(total_text)
    if len(chunks) == 0:
        return None, model
        
    with st.spinner(f"正在将内容（共 {len(chunks)} 块）存入向量数据库（首次运行较慢，请稍候）..."):
        embeddings = model.encode(chunks).tolist()
        
        # 清空旧数据防止重复
        try:
            collection.delete(where={})
        except:
            pass
            
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[str(i) for i in range(len(chunks))]
        )
    return collection, model

# 初始化
collection, local_model = init_chroma_db()

# 4. 网页交互界面
if collection is not None:
    st.success(f"知识库加载完成！共包含 {collection.count()} 个文本片段。")
    
    question = st.text_input("请输入你要查询的问题：")
    
    if question:
        with st.spinner("正在知识库中检索..."):
            q_embedding = local_model.encode([question]).tolist()[0]
            results = collection.query(
                query_embeddings=[q_embedding],
                n_results=3 # 找最相关的 3 段
            )
            
            retrieved_chunks = results['documents'][0]
            context = "\n\n".join(retrieved_chunks)
            
            with st.expander("查看 AI 检索到的参考资料"):
                st.write(context)
                
        with st.spinner("AI 正在总结回答..."):
            prompt = f"根据以下资料片段回答问题。如果资料中没有答案，请说不知道。\n资料：\n{context}\n问题：{question}"
            response = client.chat.completions.create(
                model="glm-4-flash",
                messages=[{"role": "user", "content": prompt}],
            )
            st.success("AI 回答：")
            st.write(response.choices[0].message.content)