# test_llama.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# 模型路径
model_path = "/home/eyzhang/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"

# 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 加载模型
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto" if device=="cuda" else None, load_in_8bit=True)
# model.to(device)

# 测试生成一句话
prompt = "Hello, how are you?"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# 生成
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=50)

# 解码
text = tokenizer.decode(output[0], skip_special_tokens=True)
print("生成结果:")
print(text)
