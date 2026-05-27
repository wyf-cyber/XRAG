import streamlit as st
import requests
import mimetypes
import os
import json

BASE_URL = "http://localhost:9881"

st.set_page_config(page_title="RAG Chatbot Tester", layout="wide")
st.title("🤖 RAG Chatbot API 测试工具")

def clear_database():
    response = requests.post(f"{BASE_URL}/clear-database")
    return response.json()

def upload_file(file):
    if not file:
        return {"error": "未选择文件"}
    file_name = file.name
    content_type = mimetypes.guess_type(file_name)[0] or "application/octet-stream"
    files = {'file': (file_name, file, content_type)}
    response = requests.post(f"{BASE_URL}/upload-document", files=files)
    return response.json()

def upload_image(file):
    if not file:
        return {"error": "未选择图片"}
    file_name = file.name
    content_type = mimetypes.guess_type(file_name)[0] or "application/octet-stream"
    files = {'file': (file_name, file, content_type)}
    response = requests.post(f"{BASE_URL}/upload-image", files=files)
    return response.json()

def process_image_url(image_url):
    payload = {"image_url": image_url}
    response = requests.post(f"{BASE_URL}/process-image-url", json=payload)
    return response.json()

def list_images():
    response = requests.get(f"{BASE_URL}/list-images")
    return response.json()

def chat_with_bot(query):
    payload = {"query": query}
    response = requests.post(f"{BASE_URL}/chat", json=payload)
    return response.json()

# --- 页面布局 ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📄 上传文档", "🖼️ 上传图片", "🌐 图片路径/链接", "🧹 清空数据库", "🖼️ 图片列表", "💬 聊天"
])

with tab1:
    st.header("📄 上传文档")
    doc_file = st.file_uploader("选择文档文件", type=None)
    if st.button("上传文档"):
        if doc_file:
            result = upload_file(doc_file)
            st.json(result)
        else:
            st.warning("请上传文件")

with tab2:
    st.header("🖼️ 上传图片")
    img_file = st.file_uploader("选择图片文件", type=["png", "jpg", "jpeg", "gif", "bmp", "webp"])
    if st.button("上传图片"):
        if img_file:
            result = upload_image(img_file)
            st.json(result)
        else:
            st.warning("请上传图片")

with tab3:
    st.header("🌐 图片路径或链接")
    image_url = st.text_input("输入图片路径或完整 URL（不会自动加 http）")
    if st.button("处理图片链接"):
        if image_url:
            result = process_image_url(image_url)
            st.json(result)
        else:
            st.warning("请输入图片路径或 URL")

with tab4:
    st.header("🧹 清空数据库")
    if st.button("清除向量数据库"):
        result = clear_database()
        st.json(result)

with tab5:
    st.header("🖼️ 图片列表")
    if st.button("列出所有图片"):
        result = list_images()
        st.json(result)

with tab6:
    st.header("💬 与 RAG 机器人对话")
    query = st.text_input("请输入你的问题")
    if st.button("发送提问"):
        if query:
            result = chat_with_bot(query)
            st.markdown("### 回答：")
            if "answer" in result:
                st.markdown(result["answer"])
            else:
                st.code(json.dumps(result, indent=2))
