# worker
支持手机访问的ai问答助手
# Worker AI Assistant（工人知识助手）

一个基于大语言模型（LLM）的移动端智能问答助手，旨在帮助一线工人通过手机直接查询操作手册。

## 技术栈
- 前端/部署：Streamlit (部署于 Streamlit Cloud)
- 大模型：智谱 GLM-4-Flash
- 核心逻辑：读取本地知识库文件，拼接 Prompt 后调用 API 生成回答。

## 在线体验
[点击这里访问应用](https://worker-7bchbaxreyyykbsvs3sqtd.streamlit.app/)

## 本地运行方法
1. 安装依赖：`pip install -r requirements.txt`
2. 配置环境变量：在根目录新建 `.env` 文件，写入 `ZHIPU_API_KEY="你的Key"`
3. 启动应用：`streamlit run web_app.py`
