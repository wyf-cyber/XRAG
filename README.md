# RAG-Based LLM Chatbot

基于本地 GLM-4 模型、m3e embedding model 和 Milvus Lite 的多模态 RAG 聊天机器人。

## 项目概述

该项目是一个文档聊天机器人应用程序，允许用户上传多种格式的文档，然后使用 RAG（检索增强生成）技术与文档内容进行对话。

主要组件：
- **嵌入模型**: 使用 m3e-base 生成文本嵌入
- **向量数据库**: 使用 Milvus Lite 存储文档嵌入
- **语言模型**: 使用本地 glm-4 处理对话

## 支持的文件类型

系统支持多种文件格式，包括：
- PDF文档 (`.pdf`)
- Word文档 (`.doc`, `.docx`)
- Excel表格 (`.xls`, `.xlsx`)
- PowerPoint演示文稿 (`.ppt`, `.pptx`)
- 文本文件 (`.txt`)
- Markdown文件 (`.md`)
- HTML文件 (`.html`)
- RTF文件 (`.rtf`)
- OpenDocument文本 (`.odt`)
- 图片文件(`.png`, `.jpg`, `.`)

## 优势

- **完全嵌入式**: Milvus Lite 直接在应用内运行，不需要单独的服务
- **轻量级**: Milvus Lite 使用 SQLite 作为存储后端，易于部署和使用
- **高性能**: 结合高质量的嵌入和先进的 LLM 提供快速的问答
- **易于使用**: 简单的 Streamlit 界面，无需复杂配置，同时配置封装 API 接口可供前端调用

## 使用说明

1. 分别运行主文件夹和MinerU文件夹内的 environment.yml 创建 conda 环境
2. 使用 ./start.sh 文件启动后端服务
3. 运行 streamlit run test_api.py 启动可视化测试页面

## 系统要求

- Python 3.10
- 至少 4GB 内存
- 足够的存储空间用于模型和向量数据库
- 多模态和大语言模型接口

## 技术栈

- **FastAPI**: 用于构建API服务
- **Milvus Lite**: 用作嵌入式向量数据库
- **Langchain**: 用于文档处理和检索
- **HuggingFace Embeddings**: 用于生成文本嵌入向量
- **GLM-4-9B模型**: 用于生成回答
- **GLM-4v-9B模型**：用于处理图片

## API接口

### 1. 上传文档

- **URL**: `http://localhost:9888/upload-document`
- **方法**: `POST`
- **参数**: 表单参数 `file`（支持多种文件格式）
- **响应示例**:
  ```json
  {
    "job_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
    "status": "processing",
    "message": "Document uploaded and processing started",
    "filename": "document.pdf"
  }
  ```

### 2. 获取文档处理状态

- **URL**: `http://localhost:9888/job-status/{job_id}`
- **方法**: `GET`
- **参数**: 路径参数 `job_id`（文件上传时返回的任务ID）
- **响应示例**:
  ```json
  {
    "job_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
    "status": "completed",
    "message": "Document processing successfully completed",
    "filename": "temp.pdf"
  }
  ```

### 3. 清空数据库

- **URL**: `http://localhost:9888/clear-database`
- **方法**: `POST`
- **参数**: 无
- **响应示例**:
  ```json
  {
    "status": "success",
    "message": "✅ 向量数据库已成功清空！"
  }
  ```

### 4. RAG对话

- **URL**: `http://localhost:9888/chat`
- **方法**: `POST`
- **参数**: JSON `{"query": "你的问题"}`
- **响应示例**:
  ```json
  {
    "answer": "I am an AI assistant developed by Wuhan University, designed to provide assistance and support based on a vast array of information."
  }
  ```

## 使用说明

### 1. 安装依赖

```bash
# 使用 environment.yml
conda env create -f environment.yml
```

### 2. 启动API服务

```bash
./start.sh
```

服务器将在 http://localhost:9881 上运行。

### 3. 测试API

可以使用提供的测试脚本进行API测试：

```bash
streamlit run test_api.py
```

测试脚本会执行相应操作并显示API响应结果。

## 效果展示

![1](./assets/文档处理.png)
![2](./assets/查询结果1.png)
![3](./assets/查询结果2.png)
![4](./assets/查询.png)