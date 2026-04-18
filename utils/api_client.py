import requests
import time
from typing import Dict, List, Optional

class APIClient:
    def __init__(self, base_url: str, api_key: str, model_name: str, max_retries: int = 3, retry_delay: float = 1.0):
        self.base_url = base_url
        self.api_key = api_key
        self.headers = {
            "Authorization": api_key,
            "Content-Type": "application/json"
        }
        self.model_name = model_name
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def call_llm(self, prompt: str, temperature: float = 0.7) -> Optional[str]:
        """调用大模型API，带重试和异常处理"""
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature
        }

        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.base_url,
                    headers=self.headers,
                    json=payload,
                    timeout=1000
                )
                response.raise_for_status()
                result = response.json()
                return result["choices"][0]["message"]["content"]
            except Exception as e:
                print("API调用失败 (尝试 {}/{}): {}".format(attempt+1, self.max_retries, str(e)))
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))  # 指数退避
                else:
                    print("达到最大重试次数，放弃本次调用")
                    return None

    def call_knowledge_graph(self, kg_url: str, params: Dict) -> Optional[Dict]:
        """调用知识图谱API，带重试、异常处理"""
        headers = {
            "Content-Type": "application/json"
        }
        for attempt in range(self.max_retries):
            try:
                response = requests.get(
                    kg_url,
                    headers=headers,
                    params=params,
                    timeout=1000
                )
                response.raise_for_status()
                return response.json()
            except Exception as e:
                print("知识图谱API调用失败 (尝试 {}/{}): {}".format(attempt+1, self.max_retries, str(e)))
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))  # 指数退避
                else:
                    print("达到最大重试次数，放弃本次调用")
                    return None