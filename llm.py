from datetime import datetime
from openai import OpenAI
import base64
import requests

def get_completion_glm(prompt: str, model: str, temperature: float, api_key: str, max_tokens: int):
    """获取GLM回答"""
    try:
        # 使用自定义 API 端点
        URL = "http://aliyun01.server.pmnlplab.top:61585/v1"
        client = OpenAI(api_key='EMPTY', base_url=URL)
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": "你是谁？"},
                {"role": "assistant", "content": "我是武汉大学RAG知识库助手，我可以帮助你回答问题。"},
                {"role": "user", "content": "你有什么功能？"},
                {"role": "assistant", "content": "我可以帮助你回答问题，你可以问我任何问题。你可以上传文件，我可以通过阅读文件来回答问题。"},
                {"role": "user", "content": "今天是几号？"},
                {"role": "assistant", "content": "今天的日期是：" + datetime.now().strftime("%Y-%m-%d")},  # 用函数给出实时时刻
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        return f"调用失败：{str(e)}"

# 多模态LLM接口
# 将图片转换为 base64 编码
def image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

# 调用 FastAPI 服务器的接口
def get_description(image_path: str):
    query = "请分析图片的特征和内容和所属类别及相关的关键词并给出详细的描述以便后续按照描述查找图片，如果图片中有文字内容，请在描述的时候复述图片中的所有文字内容"

    # 将本地图片转换为 base64 编码
    image_base64 = image_to_base64(image_path)
    
    # 创建请求的 payload
    payload = {
        "query": query,
        "image": image_base64
    }
    
    # 服务器 URL
    api_url = "http://localhost:34567/query/"
    
    # 发送 POST 请求到 FastAPI 服务器
    response = requests.post(api_url, json=payload)
    
    # 处理返回的响应
    if response.status_code == 200:
        result = response.json()
        # print("Model Response:", result["response"])
        return result["response"]
    else:
        return "Failed to get a response from the model:" + response.status_code