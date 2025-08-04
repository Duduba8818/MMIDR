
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
    
    # 计算联合分布
    joint_dist = torch.zeros((len(tokenizer), len(tokenizer)), device=device)
    for t1, t2 in zip(tokens1, tokens2):
        joint_dist[t1, t2] += 1
    joint_dist += 1e-10  # 添加平滑因子
    joint_dist /= joint_dist.sum()
    
    # 计算边缘分布
    p_x = joint_dist.sum(dim=1)
    p_y = joint_dist.sum(dim=0)
    
    # 使用Jensen-Shannon散度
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
    # 获取当前比例的文本
    current_text = split_text_by_sentences(text, scale)
    scale_mi_scores = []
    
    # 对当前比例进行多次重写和计算
    for _ in range(num_iterations):
        rewritten_text = generate_with_ollama(current_text)
        mi = calculate_mutual_information(current_text, rewritten_text)
        scale_mi_scores.append(mi)
    
    # 返回当前尺度的平均分数
    return np.mean(scale_mi_scores)

def analyze_text(original_text):
    """
    分析文本并返回各个尺度的MMIDR分数
    """
    scales = [0.33, 0.67, 1.0]
    entropy_orig = calculate_entropy(original_text)
    
    # 计算每个尺度的MMIDR分数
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





def analyze_stochastic_process(original_mi_scores, iterations=3):
    """
    分析互信息随重写过程的演化过程
    Args:
        original_mi_scores: 原始互信息分数序列
        iterations: 重写迭代次数
    Returns:
        信息演化的特征
    """
    try:
        dt = 1.0 / iterations
        t = np.arange(0, 1.0, dt)
        
        # 模拟维纳过程的随机扰动
        dW = np.random.normal(0, np.sqrt(dt), len(t))
        
        # 计算互信息的变化率
        dI = np.gradient(original_mi_scores) 
        
        # 计算随机微分方程
        sde_evolution = dI * dt + np.sqrt(dt) * dW
        
        # 分析演化特征
        stability_metric = np.std(sde_evolution)  # 稳定性度量
        trend = np.mean(dI)  # 变化趋势
        
        return {
            'stability': stability_metric,
            'trend': trend,
            'evolution': sde_evolution.tolist()
        }
    except Exception as e:
        print(f"随机过程分析出现错误: {str(e)}")
        return None

def estimate_variational_bound(text, rewritten_text, scale):
    """
    估计互信息的变分上界
    Args:
        text: 原始文本
        rewritten_text: 重写后的文本
        scale: 当前尺度
    Returns:
        变分上界估计
    """
    try:
        # 计算经验互信息
        mi = calculate_mutual_information(text, rewritten_text)
        
        # 估计变分上界 (简化版本)
        text_length = len(text)
        empirical_bound = mi + np.log(text_length)
        
        return {
            'mi': mi,
            'bound': empirical_bound,
            'scale': scale
        }
    except Exception as e:
        print(f"变分上界估计出现错误: {str(e)}")
        return None

def augmented_analyze_text(original_text):
    """
    扩展的文本分析函数,包含理论验证
    """
    try:
        # 获取原始MMIDR分析结果
        base_results = analyze_text(original_text)
        
        # 存储额外的理论分析结果
        theoretical_analysis = {
            'stochastic_process': {},
            'variational_bounds': {}
        }
        
        # 对每个尺度进行理论分析
        for scale in [0.33, 0.67, 1.0]:
            scale_text = split_text_by_sentences(original_text, scale)
            rewritten = generate_with_ollama(scale_text)
            
            # 1. 随机过程分析
            mi_scores = []
            for _ in range(3):  # 收集3次重写的互信息
                new_rewrite = generate_with_ollama(scale_text)
                mi = calculate_mutual_information(scale_text, new_rewrite)
                mi_scores.append(mi)
            
            stoch_analysis = analyze_stochastic_process(mi_scores)
            if stoch_analysis:
                theoretical_analysis['stochastic_process'][f'scale_{int(scale*100)}'] = stoch_analysis
            
            # 2. 变分上界估计
            var_bound = estimate_variational_bound(scale_text, rewritten, scale)
            if var_bound:
                theoretical_analysis['variational_bounds'][f'scale_{int(scale*100)}'] = var_bound
        
        # 合并结果
        base_results['theoretical_analysis'] = theoretical_analysis
        
        return base_results
        
    except Exception as e:
        print(f"理论分析过程中出现错误: {str(e)}")
        return analyze_text(original_text)  # 如果理论分析失败,返回基础分析结果

def print_augmented_results(results):
    """
    扩展的结果打印函数,包含理论分析结果
    """
    # 首先打印基础结果
    print_results(results)
    
    # 如果有理论分析结果,打印补充信息
    if 'theoretical_analysis' in results:
        print("\n======= 补充理论分析 =======")
        
        # 打印随机过程分析结果
        if 'stochastic_process' in results['theoretical_analysis']:
            print("\n随机过程分析:")
            for scale, analysis in results['theoretical_analysis']['stochastic_process'].items():
                print(f"\n{scale}:")
                print(f"信息稳定性: {analysis['stability']:.4f}")
                print(f"变化趋势: {analysis['trend']:.4f}")
        
        # 打印变分上界结果
        if 'variational_bounds' in results['theoretical_analysis']:
            print("\n变分上界估计:")
            for scale, bound in results['theoretical_analysis']['variational_bounds'].items():
                print(f"\n{scale}:")
                print(f"互信息: {bound['mi']:.4f}")
                print(f"估计上界: {bound['bound']:.4f}")

def main():
    while True:
        text = input("请输入要分析的文本（输入'quit'退出）：")
        if text.lower() == 'quit':
            break
        
        try:
            print("开始多尺度分析...")
            # 使用扩展的分析函数
            results = augmented_analyze_text(text)
            # 使用扩展的打印函数
            print_augmented_results(results)
            
        except Exception as e:
            print(f"分析过程中出现错误: {str(e)}")
        
        print("\n")
if __name__ == "__main__":
    main()