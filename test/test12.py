import numpy as np
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
from transformers import GPT2Tokenizer
import torch
import math
import requests
import json

# 初始化分词器
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

def call_ollama_api(prompt, text, temperature=0):
    """
    调用Ollama API生成文本
    
    参数:
    prompt (str): 引导文本生成的提示。
    text (str): 要完成的初始文本（可以为空）。
    temperature (float): 文本生成的温度参数（默认：0）。
    
    返回:
    str: 生成的文本。
    """
    url = "http://localhost:11434/api/generate"
    data = {
        "model": "llama3.1",
        "prompt": f"{prompt}\n{text}",
        "stream": False,
        "temperature": temperature
    }
    response = requests.post(url, json=data)
    if response.status_code == 200:
        return json.loads(response.text)['response']
    else:
        raise Exception(f"API调用失败，状态码 {response.status_code}")

def generate_with_ollama(text):
    """
    使用Ollama生成类似的文本
    """
    prompt = "Please write a text similar to the topic and content below.Maintain the same length as the text given you."
    return call_ollama_api(prompt, text, temperature=0)

def calculate_mutual_information(text1, text2):
    """使用Jensen-Shannon散度计算互信息的近似值"""
    tokens1 = tokenizer.encode(text1)
    tokens2 = tokenizer.encode(text2)
    
    # 计算联合分布
    joint_dist = np.zeros((len(tokenizer), len(tokenizer)))
    for t1, t2 in zip(tokens1, tokens2):
        joint_dist[t1, t2] += 1
    joint_dist += 1e-10  # 添加平滑因子
    joint_dist /= joint_dist.sum()
    
    # 计算边缘分布
    p_x = joint_dist.sum(axis=1)
    p_y = joint_dist.sum(axis=0)
    
    # 使用Jensen-Shannon散度
    mi = jensenshannon(p_x, p_y)
    
    return -math.log(mi) if mi > 0 else float('inf')

def calculate_entropy(text):
    """计算文本的熵"""
    tokens = tokenizer.encode(text)
    _, counts = np.unique(tokens, return_counts=True)
    return entropy(counts)

def calculate_mcmis_c(original_text, continuation):
    """计算MCMIS+C分数"""
    return calculate_mutual_information(original_text, continuation)

def analyze_text(original_text, generated_text):
    """分析文本并返回所有特征"""
    mcmis_c = calculate_mcmis_c(original_text, generated_text)
    entropy_orig = calculate_entropy(original_text)
    entropy_gen = calculate_entropy(generated_text)
    
    return {
        "mcmis_c": mcmis_c,
        "entropy_original": entropy_orig,
        "entropy_generated": entropy_gen,
        "generated_text": generated_text
    }

def print_results(results, original_text):
    """打印分析结果"""
    original_length = len(tokenizer.encode(original_text))
    generated_length = len(tokenizer.encode(results['generated_text']))
    
    print(f"\n原文长度: {original_length} tokens")
    print(f"\nMCMIS+C 分数: {results['mcmis_c']:.4f}")
    print(f"原文熵: {results['entropy_original']:.4f}")
    print(f"生成文本熵: {results['entropy_generated']:.4f}")
    print("\n生成的文本:")
    print(results['generated_text'])
    print(f"生成文本长度: {generated_length} tokens")

def main():
    while True:
        text = input("请输入要分析的文本（输入'quit'退出）：")
        if text.lower() == 'quit':
            break
        
        try:
            print("正在使用Ollama生成类似文本...")
            generated_text = generate_with_ollama(text)
            
            print("开始分析文本...")
            results = analyze_text(text, generated_text)
            print_results(results, text)
        except Exception as e:
            print(f"分析过程中出现错误: {str(e)}")
        
        print("\n")

if __name__ == "__main__":
    main()