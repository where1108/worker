import os
import streamlit as st
from dotenv import load_dotenv
from zhipuai import ZhipuAI

# 1. 设置网页的标题和图标
st.set_page_config(page_title="工人知识助手", page_icon="🤖")
st.title("🤖 工人知识助手")
st.write("请在下方输入你的问题，AI 会根据操作手册回答。")

# 2. 读取配置和资料
load_dotenv()
client = ZhipuAI(api_key=os.getenv("ZHIPU_API_KEY"))

# 读取你的 note.txt（你可以把这个换成真实的工人操作手册）
with open("note.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 3. 做一个输入框给工人用
question = st.text_input("请输入你的问题（例如：我的项目代号是什么？）")

# 4. 如果工人点了回车或者输入了问题
if question:
    with st.spinner("AI 正在思考中..."):
        prompt = f"根据以下资料回答问题。\n资料：{text}\n问题：{question}"
        
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[{"role": "user", "content": prompt}],
        )
        
        # 把结果展示在网页上
        st.success("AI 回答：")
        st.write(response.choices[0].message.content)