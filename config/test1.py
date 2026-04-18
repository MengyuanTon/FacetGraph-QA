import requests

url = "https://volley.inner.yzint.cn/v1/chat/completions"

data = {
    "model": "qwen3.5-plus",
    "messages": [
      {
        "role": "user",
        "content": "你好，测试接口是否正常"
      }
    ],
}
headers = {
    "Authorization": "sk-47eb1dc812fee85e58f0f5227d3930c2de019f2b",
    "Content-Type": "application/json"
}

response = requests.post(url, headers=headers, json=data, timeout=30)
print(response.json())

# sk-d87f622a4de14d1ba433b2ad7a30ee34