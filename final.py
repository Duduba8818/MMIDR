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

# 检查是否有可用的GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def call_ollama_api(prompt, text, temperature=0):
    """
    调用Ollama API生成文本
    """
    url = "http://localhost:11434/api/generate"
    data = {
        "model": "llama2",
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
    prompt = "Please write a text similar to the topic and content below. Maintain the same length as the text given you."
    return call_ollama_api(prompt, text, temperature=0)

def calculate_mutual_information(text1, text2):
    """使用Jensen-Shannon散度计算互信息的近似值"""
    tokens1 = torch.tensor(tokenizer.encode(text1), device=device)
    tokens2 = torch.tensor(tokenizer.encode(text2), device=device)
    
 
    joint_dist = torch.zeros((len(tokenizer), len(tokenizer)), device=device)
    for t1, t2 in zip(tokens1, tokens2):
        joint_dist[t1, t2] += 1
    joint_dist += 1e-10  
    joint_dist /= joint_dist.sum()
    

    p_x = joint_dist.sum(dim=1)
    p_y = joint_dist.sum(dim=0)
    

    m = 0.5 * (p_x + p_y)
    js_div = 0.5 * (torch.sum(p_x * torch.log2(p_x / m)) + torch.sum(p_y * torch.log2(p_y / m)))
    mi = torch.sqrt(js_div).item()
    
    return -math.log(mi) if mi > 0 else float('inf')

def calculate_entropy(text):
    """计算文本的熵"""
    tokens = torch.tensor(tokenizer.encode(text), device=device)
    unique, counts = torch.unique(tokens, return_counts=True)
    probs = counts.float() / len(tokens)
    return -(probs * torch.log2(probs)).sum().item()

def split_text_by_sentences(text, scale):
    """
    按句子比例分割文本
    """
    sentences = text.split('.')  
    sentences = [s.strip() for s in sentences if s.strip()]
    num_sentences = len(sentences)
    split_point = int(num_sentences * scale)
    selected_sentences = sentences[:split_point]
    return '. '.join(selected_sentences) + '.'

def calculate_mmidr_for_scale(text, scale, num_iterations=3):
    """
    计算特定尺度的MMIDR分数
    """
   
    current_text = split_text_by_sentences(text, scale)
    scale_mi_scores = []
    
 
    for _ in range(num_iterations):
        rewritten_text = generate_with_ollama(current_text)
        mi = calculate_mutual_information(current_text, rewritten_text)
        scale_mi_scores.append(mi)
    

    return np.mean(scale_mi_scores)

def analyze_text(original_text):
    """
    分析文本并返回各个尺度的MMIDR分数
    """
    scales = [0.33, 0.67, 1.0]
    entropy_orig = calculate_entropy(original_text)
    
 
    scale_scores = {}
    for scale in scales:
        score = calculate_mmidr_for_scale(original_text, scale)
        scale_scores[f"scale_{int(scale*100)}"] = score
    
    return {
        "scale_scores": scale_scores,
        "entropy_original": entropy_orig,
    }

def print_results(results):
    """打印分析结果"""
    print("\n======= MMIDR分析结果 =======")
    print(f"原文熵: {results['entropy_original']:.4f}")
    print("\n各尺度MMIDR分数:")
    for scale, score in results['scale_scores'].items():
        print(f"{scale}: {score:.4f}")

def main():
    while True:
        text = input("请输入要分析的文本（输入'quit'退出）：")
        if text.lower() == 'quit':
            break
        
        try:
            print("开始多尺度分析...")
            results = analyze_text(text)
            print_results(results)
        except Exception as e:
            print(f"分析过程中出现错误: {str(e)}")
        
        print("\n")

if __name__ == "__main__":
    main()