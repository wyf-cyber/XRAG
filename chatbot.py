import os
import logging
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from llm import get_completion_glm
from pymilvus import MilvusClient
from langchain_core.documents import Document
from typing import List, Dict, Tuple, Union

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 添加文件名提取的 prompt
FILE_EXTRACT_PROMPT = """
请从以下查询中提取文件名和文件类型信息。如果没有找到相关信息，返回空值。

用户查询: {query}

请严格按照以下JSON格式返回结果，不要添加任何其他内容，不要有任何换行或缩进：
{{"filename": "提取的文件名", "filetype": "提取的文件类型"}}

注意:
1. 文件名应该包含扩展名
2. 文件类型应该是大写的扩展名（如PDF、DOC、JPG等）
3. 如果无法提取，相应字段返回null
4. 返回的JSON必须是单行无缩进格式
5. 不要在JSON前后添加任何说明、代码块标记或其他文本
"""

class CustomRetriever:
    """自定义检索器，使用MilvusClient直接检索文档"""

    def __init__(self, client, collection_name, embeddings, k=10, output_fields=None):
        self.client = client
        self.collection_name = collection_name
        self.embeddings = embeddings
        self.k = k
        self.output_fields = output_fields or ["text", "metadata"]
        self.title_boost = 1.5  # 标题匹配的权重提升
        self.threshold_first = 0.7
        self.threshold_second = 0.62
        self.llm_model = "glm-4"
        self.llm_temperature = 0.7
        self.api_key = "EMPTY"
        self.max_tokens = 2048

    def _extract_file_info(self, query: str) -> tuple:
        """使用 LLM 提取查询中的文件名和类型信息"""
        try:
            logger.info(f"尝试从查询中提取文件信息: {query}")
            response = get_completion_glm(
                prompt=FILE_EXTRACT_PROMPT.format(query=query),
                model="glm-4",
                temperature=self.llm_temperature,
                api_key=self.api_key,
                max_tokens=self.max_tokens
            )
            
            # 清理响应，移除所有换行符和多余空格
            cleaned_response = response.strip().replace('\n', '').replace('```json', '').replace('```', '')
            logger.info(f"LLM返回的清理后响应: {cleaned_response}")
            
            # 尝试解析JSON
            import json
            import re
            
            # 尝试从响应中提取JSON对象
            json_match = re.search(r'({.*?})', cleaned_response)
            if json_match:
                json_str = json_match.group(1)
                logger.info(f"提取的JSON字符串: {json_str}")
                result = json.loads(json_str)
            else:
                # 如果没有找到JSON格式，尝试直接解析整个响应
                result = json.loads(cleaned_response)
            
            filename = result.get("filename")
            filetype = result.get("filetype")
            
            if filename and filetype:
                logger.info(f"成功提取文件信息 - 文件名: {filename}, 类型: {filetype}")
                return filename, filetype
            else:
                logger.warning(f"LLM返回的JSON格式正确，但未包含有效的文件名或类型")
                raise ValueError("未提取到有效的文件名或类型")
                
        except Exception as e:
            logger.warning(f"文件信息提取失败: {str(e)}")
            # 尝试使用正则表达式直接从查询中提取文件名和类型
            try:
                import re
                # 查找包含扩展名的文件名模式
                file_pattern = re.search(r'([a-zA-Z0-9_\u4e00-\u9fa5]+\.[a-zA-Z0-9]+)', query)
                if file_pattern:
                    full_filename = file_pattern.group(1)
                    extension = full_filename.split('.')[-1].upper()
                    logger.info(f"通过正则表达式提取 - 文件名: {full_filename}, 类型: {extension}")
                    return full_filename, extension
            except Exception as regex_error:
                logger.warning(f"正则表达式提取也失败: {str(regex_error)}")
            
            return None, None

    def get_relevant_documents(self, query):
        """
        检索相关文档，同时分离图片数据，返回(文档列表, 图片数据列表)的元组
        """
        logger.info("正在将查询转换为向量...")
        query_vector = self.embeddings.embed_query(query)
        logger.info(f"查询向量前5维: {query_vector[:5]}")

        logger.info("正在执行向量相似性搜索...")
        try:
            # 初始化结果列表
            documents = []
            image_data = []
            final_results = []
            
            # 使用 LLM 提取文件名和类型
            filename_matches = []
            query_filename, query_doctype = self._extract_file_info(query)
            
            # 如果提取成功，进行文件名精准匹配
            if query_filename and query_doctype:
                logger.info(f"LLM 检测到文件名查询: {query_filename}, 类型: {query_doctype}")
                
                # 获取所有文档的元数据
                all_docs = self.client.query(
                    collection_name=self.collection_name,
                    filter="",
                    output_fields=["metadata"],
                    limit=200
                )
                
                # 处理匹配逻辑
                for doc in all_docs:
                    # 如果已经找到足够的精确匹配，则停止
                    if len(filename_matches) >= 15:
                        logger.info(f"已达到精确匹配数量上限(15)，停止匹配")
                        break
                        
                    metadata = doc.get("metadata", {})
                    filename = metadata.get("filename", "")
                    doctype = metadata.get("document_type", "")
                    
                    # 使用更灵活的匹配逻辑
                    if (filename.lower() == query_filename.lower() and doctype == query_doctype) or \
                       (query_filename.lower() in filename.lower() and doctype == query_doctype):
                        matched_doc = self.client.get(
                            collection_name=self.collection_name,
                            ids=[doc["id"]],
                            output_fields=self.output_fields
                        )
                        if matched_doc:
                            filename_matches.extend(matched_doc)
                            logger.info(f"找到匹配: {filename} ({doctype})")

            # 执行向量搜索
            vector_results = []
            if not filename_matches:
                logger.info("未找到精确匹配，仅执行向量搜索...")
                vector_results = self.client.search(
                    collection_name=self.collection_name,
                    data=[query_vector],
                    limit=min(self.k, 10),  # 限制模糊查询结果不超过10个
                    output_fields=self.output_fields,
                )
                
                if vector_results:
                    final_results = vector_results[0]
            else:
                logger.info("找到精确匹配，合并精确匹配和向量搜索结果...")
                # 同时执行向量搜索，以便可能找到更多相关内容
                vector_results = self.client.search(
                    collection_name=self.collection_name,
                    data=[query_vector],
                    limit=min(self.k, 10),  # 限制模糊查询结果不超过10个
                    output_fields=self.output_fields,
                )
                
                # 合并结果，优先使用精确匹配，但限制总数
                final_results = filename_matches[:15]  # 限制精确匹配结果不超过15个
                
                # 如果有向量搜索结果，添加不重复的结果，但总数不超过25个
                if vector_results:
                    exact_ids = set(item.get("id") for item in final_results)
                    for item in vector_results[0]:
                        if len(final_results) >= 25:  # 限制总结果数量不超过25个
                            break
                        if item.get("id") not in exact_ids:
                            final_results.append(item)

            logger.info(f"Milvus 返回的结果数量: {len(final_results)}")

            # 处理所有结果
            for idx, hit in enumerate(final_results):
                entity = hit.get("entity", hit)
                similarity = hit.get('distance', None)  # 使用 get 方法安全访问 score
                text = entity.get("text", "")
                metadata = entity.get("metadata", {})
                
                # 如果相似度为None或低于阈值，直接跳过舍弃
                # 对于精确匹配的结果，即使没有相似度也应该保留
                if similarity is None:
                    if hit in filename_matches:
                        # 精确匹配的结果，即使没有相似度也保留
                        pass
                    else:
                        # 非精确匹配且没有相似度的结果跳过
                        continue
                elif similarity < self.threshold_first:
                    # 相似度低于阈值的结果跳过
                    continue

                logger.info(f'命中 {idx+1}: 相似度：[{similarity}]，文档名称：[{metadata.get("filename", "")}], 文本内容:[{text}]')
                
                # 如果是图片，创建图片数据结构
                if metadata.get("document_type") in ["JPG", "JPEG", "PNG", "GIF", "BMP", "WEBP"]:
                    image_base64 = metadata.get("image_base64", "")
                    filename = metadata.get("filename", "")
                    mime_type = metadata.get("mime_type", "")
                    
                    if image_base64:
                        # 将图片数据添加到专门的列表中，而不是文本内容
                        image_info = {
                            "filename": filename,
                            "description": text,  # 使用描述作为文本内容
                            "mime_type": mime_type,
                            "base64_data": image_base64
                        }
                        image_data.append(image_info)
                        
                        # 为LLM创建只包含描述的文本
                        text_for_llm = f"图片: {filename}\n描述: {text}"
                        doc = Document(page_content=text_for_llm, metadata=metadata)
                        documents.append(doc)
                        logger.info(f"添加图片数据: {filename}")
                    
                else:
                    # 对于非图片数据，正常处理
                    if text.strip():
                        doc = Document(page_content=text, metadata=metadata)
                        documents.append(doc)
                    else:
                        logger.warning("命中项中 text 字段为空，已跳过。")

            # 如果处理结果为空且检索结果不为空，应当取第一个作为答案（相似度最高的文段）
            logger.info(f"模糊查询结果为空且向量库检索结果不为空，尝试使用新阈值{ self.threshold_second }进行2次筛选。")
            if len(final_results) > 0 and len(documents) == 0:
                res = final_results[0]
                entity = res.get('entity', res)
                similarity = res.get('distance', None)  # 使用 get 方法安全访问 score
                text = entity.get("text", "")
                metadata = entity.get("metadata", {})
                
                # 如果相似度为None或低于二级阈值，依然跳过
                if similarity is None or similarity < self.threshold_second:
                    logger.info(f"相似度[{similarity}]，未满足要求。")
                    return [], []

                logger.info(f'命中 1: 相似度：[{similarity}]，文档名称：[{metadata.get("filename", "")}], 文本内容:[{text}]')
                
                # 如果是图片，创建图片数据结构
                if metadata.get("document_type") in ["JPG", "JPEG", "PNG", "GIF", "BMP", "WEBP"]:
                    image_base64 = metadata.get("image_base64", "")
                    filename = metadata.get("filename", "")
                    mime_type = metadata.get("mime_type", "")
                    
                    if image_base64:
                        # 将图片数据添加到专门的列表中，而不是文本内容
                        image_info = {
                            "filename": filename,
                            "description": text,  # 使用描述作为文本内容
                            "mime_type": mime_type,
                            "base64_data": image_base64
                        }
                        image_data.append(image_info)
                        
                        # 为LLM创建只包含描述的文本
                        text_for_llm = f"图片: {filename}\n描述: {text}"
                        doc = Document(page_content=text_for_llm, metadata=metadata)
                        documents.append(doc)
                        logger.info(f"添加图片数据: {filename}")
                    
                else:
                    # 对于非图片数据，正常处理
                    if text.strip():
                        doc = Document(page_content=text, metadata=metadata)
                        documents.append(doc)
                    else:
                        logger.warning("命中项中 text 字段为空，已跳过。")


            logger.info(f"成功转换为 Document 对象数量: {len(documents)}, 图片数据数量: {len(image_data)}")
            return documents, image_data

        except Exception as e:
            logger.error(f"Milvus 查询失败: {e}")
            return [], []


class ChatbotManager:
    def __init__(
        self,
        model_name: str = "moka-ai/m3e-base",
        device: str = "cpu",
        encode_kwargs: dict = {"normalize_embeddings": True},
        llm_model: str = "glm-4",
        llm_temperature: float = 0.7,
        collection_name: str = "vector_db",
        api_key: str = "EMPTY",
        max_tokens: int = 2048,
    ):
        self.model_name = model_name
        self.device = device
        self.encode_kwargs = encode_kwargs
        self.llm_model = llm_model
        self.llm_temperature = llm_temperature
        self.milvus_db_file = "milvus_data/milvus.db"
        self.collection_name = collection_name
        self.api_key = api_key
        self.max_tokens = max_tokens

        os.makedirs(os.path.dirname(self.milvus_db_file), exist_ok=True)

        logger.info(f"初始化 Embedding 模型: {model_name}，设备: {device}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
            encode_kwargs=self.encode_kwargs,
        )

        self.prompt_template = """
            You are a RAG(Retrieval-Augmented Generation) AI assistant developed by School of Computer Science, Wuhan University. Your task is to provide accurate and helpful answers based on the provided knowledge base search results.

            Knowledge Base Searching Results:
            {context}

            Additional Metadata:
            - Document Titles: {titles}
            - Document Types: {doc_types}

            User Question: {question}

            Guidelines:
            1. First and foremost, If the context is irrelative or insufficient, clearly state what information is missing and don't mention them since they aren't what user want to know.
            2. If the question is about a specific document or title, prioritize information from that document.
            3. When answering, consider the document structure and hierarchy.
            4. Provide detailed and well-explained answers, citing relevant document sections when possible.
            5. If you're unsure about any information, acknowledge the uncertainty.
            6. Please directly give the answer, without explaining the reasoning process.
            7. For image search results, mention that images and provide their descriptions.
            8. If the searching results contain pictures, please don't show it by Markdown or link or ![]() .etc in your response because they will be showed below your answer, so you can just descript them as if you have already show them below your answer sentences.
            9. All of the above information is the result of searching Wuhan University's knowledge base.
            10. Don't tell user that you can't show pictures, because we will show the pictures(if the search result contains) below your answer, so from users' views that you are able to show images.
            
            Helpful answer:
        """

        self.client = self._initialize_milvus()

        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=['context', 'question', 'titles', 'doc_types']
        )

        if self.client:
            self.retriever = CustomRetriever(
                client=self.client,
                collection_name=self.collection_name,
                embeddings=self.embeddings,
                k=10, # 设置返回的文档数量
                output_fields=["text", "metadata"]
            )
        else:
            self.retriever = None
            logger.error("Milvus 初始化失败，无法创建 Retriever")

    def _initialize_milvus(self):
        try:
            logger.info(f"连接 Milvus Lite 本地数据库：{self.milvus_db_file}")
            client = MilvusClient(self.milvus_db_file)

            collections = client.list_collections()
            logger.info(f"已有集合: {collections}")
            if self.collection_name not in collections:
                logger.warning(f"集合 '{self.collection_name}' 不存在，正在创建...")
                dim = 768
                client.create_collection(
                    collection_name=self.collection_name,
                    dimension=dim
                )
                logger.info(f"集合 '{self.collection_name}' 创建成功。")

            logger.info("Milvus 连接成功。")
            return client

        except Exception as e:
            logger.error(f"Milvus 初始化失败: {e}")
            return None
            
    def clear_database(self):
        """
        清空当前向量数据库（删除并重新创建集合）
        
        Returns:
            str: 操作结果消息
        """
        if not self.client:
            return "⚠️ 无法清空数据库，Milvus 客户端未初始化。"
            
        try:
            logger.info(f"正在清空向量数据库，集合名称: {self.collection_name}")
            
            # 检查集合是否存在
            collections = self.client.list_collections()
            if self.collection_name in collections:
                # 删除集合
                self.client.drop_collection(self.collection_name)
                logger.info(f"已删除集合: {self.collection_name}")
                
                # 重新创建集合
                dim = 768
                self.client.create_collection(
                    collection_name=self.collection_name,
                    dimension=dim
                )
                logger.info(f"已重新创建集合: {self.collection_name}")
                
                return "✅ 向量数据库已成功清空！"
            else:
                logger.warning(f"集合 {self.collection_name} 不存在，无需清空。")
                return "⚠️ 向量数据库不存在，无需清空。"
                
        except Exception as e:
            error_msg = f"清空向量数据库时发生错误: {e}"
            logger.error(error_msg)
            return f"⚠️ {error_msg}"

    def get_response(self, query: str) -> str:
        """原始的回答生成方法，仅返回文本回答"""
        if not self.retriever:
            return "⚠️ 向量数据库未初始化，请检查 Milvus 设置。"

        logger.info(f"接收到用户查询: {query}")

        docs, _ = self.retriever.get_relevant_documents(query)
        logger.info(f"返回的文档数量: {len(docs)}")

        # 提取文档内容、标题、来源和类型
        context = "\n".join([doc.page_content for doc in docs])
        titles = ", ".join(set(doc.metadata.get('title', '') for doc in docs if doc.metadata.get('title')))
        doc_types = ", ".join(set(doc.metadata.get('document_type', '') for doc in docs if doc.metadata.get('document_type')))

        logger.info(f"构建的上下文内容长度: {len(context)}")
        logger.debug(f"上下文内容:\n{context}")

        if not context.strip():
            logger.warning("⚠️ 上下文内容为空，可能未能成功检索到相关内容。")

        formatted_prompt = self.prompt.format(
            context=context,
            question=query,
            titles=titles,
            doc_types=doc_types
        )

        try:
            logger.info("正在向大语言模型发送请求...")
            response = get_completion_glm(
                prompt=formatted_prompt,
                model=self.llm_model,
                temperature=self.llm_temperature,
                api_key=self.api_key,
                max_tokens=self.max_tokens
            )
            logger.info("大语言模型返回响应成功。")
            return response
        except Exception as e:
            logger.error(f"LLM 请求失败: {e}")
            return "⚠️ 无法生成回答，请稍后再试。"
            
    def get_response_with_images(self, query: str) -> Union[str, Tuple[str, List[Dict]]]:
        """增强的回答生成方法，返回(文本回答, 图片数据列表)的元组"""
        if not self.retriever:
            return "⚠️ 向量数据库未初始化，请检查 Milvus 设置。"

        logger.info(f"接收到用户查询: {query}")

        # 检索同时获取文档和图片数据
        docs, image_data = self.retriever.get_relevant_documents(query)
        logger.info(f"返回的文档数量: {len(docs)}, 图片数量: {len(image_data)}")

        # 提取文档内容、标题、来源和类型
        context = "\n".join([doc.page_content for doc in docs])
        titles = ", ".join(set(doc.metadata.get('title', '') for doc in docs if doc.metadata.get('title')))
        doc_types = ", ".join(set(doc.metadata.get('document_type', '') for doc in docs if doc.metadata.get('document_type')))

        logger.info(f"构建的上下文内容长度: {len(context)}")
        logger.debug(f"上下文内容:\n{context}")

        if not context.strip():
            logger.warning("⚠️ 上下文内容为空，可能未能成功检索到相关内容。")
            return "未能找到与您的问题相关的信息。", []

        formatted_prompt = self.prompt.format(
            context=context,
            question=query,
            titles=titles,
            doc_types=doc_types
        )

        try:
            logger.info("正在向大语言模型发送请求...")
            response = get_completion_glm(
                prompt=formatted_prompt,
                model=self.llm_model,
                temperature=self.llm_temperature,
                api_key=self.api_key,
                max_tokens=self.max_tokens
            )
            logger.info("大语言模型返回响应成功。")
            
            # 返回文本回答和图片数据
            return response, image_data
            
        except Exception as e:
            logger.error(f"LLM 请求失败: {e}")
            return "⚠️ 无法生成回答，请稍后再试。", []
