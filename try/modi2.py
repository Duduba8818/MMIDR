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

def estimate_mmidr_bounds(text1, text2):
    """估计MMIDR的理论界限，仅计算最后一个尺度(τ=1.0)的上下界"""
    tokens1 = torch.tensor(tokenizer.encode(text1), device=device)
    tokens2 = torch.tensor(tokenizer.encode(text2), device=device)
    
    # 计算余弦相似度矩阵
    def cosine_similarity(t1, t2):
        # 转换为one-hot编码
        vocab_size = len(tokenizer)
        t1_onehot = torch.zeros(len(t1), vocab_size, device=device)
        t2_onehot = torch.zeros(len(t2), vocab_size, device=device)
        t1_onehot[torch.arange(len(t1)), t1] = 1
        t2_onehot[torch.arange(len(t2)), t2] = 1
        
        # 计算余弦相似度
        dot_product = torch.mm(t1_onehot, t2_onehot.t())
        norm1 = torch.norm(t1_onehot, dim=1).reshape(-1, 1)
        norm2 = torch.norm(t2_onehot, dim=1).reshape(1, -1)
        sim = dot_product / (norm1 * norm2 + 1e-10)
        return sim
    
    # 计算下界: E[log(P(X|R(X)))]
    def compute_lower_bound():
        sim = cosine_similarity(tokens1, tokens2)
        epsilon = 1e-10  # 避免log(0)
        log_prob = torch.log(sim + epsilon)
        bound = log_prob.mean().item()
        return bound
    
    # 计算上界: αE[g(X,R(X))] - log E[exp(αg(X,·))]E[exp(αg(·,R(X)))]
    def compute_upper_bound():
        alpha = 1.0  # 缩放参数
        g_xy = cosine_similarity(tokens1, tokens2)
        
        # 第一项
        term1 = alpha * g_xy.mean().item()
        
        # 第二项
        exp_x = torch.mean(torch.exp(alpha * g_xy), dim=1)
        exp_y = torch.mean(torch.exp(alpha * g_xy), dim=0)
        term2 = torch.log(exp_x.mean() * exp_y.mean()).item()
        
        return term1 - term2
    
    lower_bound = compute_lower_bound()
    upper_bound = compute_upper_bound()
    
    return {
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "bound_gap": upper_bound - lower_bound
    }

def analyze_stability(text, perturbation_ratios=[0.01, 0.05, 0.1]):
    """分析MMIDR在文本小扰动下的稳定性"""
    tokens = torch.tensor(tokenizer.encode(text), device=device)
    base_score = calculate_mmidr_for_scale(text, 1.0)
    
    stability_results = []
    
    for ratio in perturbation_ratios:
        perturbed_scores = []
        for _ in range(5):  # 每个扰动比例测试5次
            # 随机选择位置进行扰动
            n_perturb = max(1, int(len(tokens) * ratio))
            perturb_positions = np.random.choice(len(tokens), n_perturb, replace=False)
            
            # 创建扰动后的文本
            perturbed_tokens = tokens.clone()
            for pos in perturb_positions:
                # 随机替换为词表中的其他token
                new_token = np.random.randint(0, len(tokenizer))
                perturbed_tokens[pos] = new_token
            
            perturbed_text = tokenizer.decode(perturbed_tokens)
            perturbed_score = calculate_mmidr_for_scale(perturbed_text, 1.0)
            perturbed_scores.append(abs(perturbed_score - base_score))
        
        stability_results.append({
            "perturbation_ratio": ratio,
            "mean_score_change": np.mean(perturbed_scores),
            "std_score_change": np.std(perturbed_scores),
            "relative_sensitivity": np.mean(perturbed_scores) / ratio
        })
    
    return stability_results

def analyze_information_structure(text1, text2):
    """分析文本信息结构的相似度"""
    tokens1 = torch.tensor(tokenizer.encode(text1), device=device)
    tokens2 = torch.tensor(tokenizer.encode(text2), device=device)
    
    def get_ngram_dist(tokens, n):
        """计算n-gram分布"""
        ngrams = [tuple(tokens[i:i+n].tolist()) for i in range(len(tokens)-n+1)]
        unique, counts = np.unique(ngrams, axis=0, return_counts=True)
        return counts / len(ngrams)
    
    structure_scores = {}
    
    # 计算不同级别n-gram的分布差异
    for n in [1, 2, 3]:
        try:
            dist1 = get_ngram_dist(tokens1, n)
            dist2 = get_ngram_dist(tokens2, n)
            
            # 确保两个分布长度相同
            min_len = min(len(dist1), len(dist2))
            dist1 = dist1[:min_len]
            dist2 = dist2[:min_len]
            
            # 计算JS散度
            structure_scores[f'{n}-gram_divergence'] = \
                jensenshannon(dist1, dist2)
        except:
            structure_scores[f'{n}-gram_divergence'] = None
            
    return structure_scores

def print_results(results):
    """打印分析结果"""
    print("\n======= MMIDR分析结果 =======")
    print(f"原文熵: {results['entropy_original']:.4f}")
    print("\n各尺度MMIDR分数:")
    for scale, score in results['scale_scores'].items():
        print(f"{scale}: {score:.4f}")

def analyze_text_extended(original_text):
    """扩展的文本分析函数，包含所有分析结果"""
    # 获取基础MMIDR分析结果
    base_results = analyze_text(original_text)
    
    # 生成重写文本
    rewritten_text = generate_with_ollama(original_text)
    
    # 进行额外分析
    # extended_results = {
    #     **base_results,
    #     "theoretical_bounds": estimate_mmidr_bounds(original_text, rewritten_text),
    #     "stability_analysis": analyze_stability(original_text),
    #     "information_structure": analyze_information_structure(
    #         original_text, rewritten_text
    #     )
    # }
    extended_results = {
        **base_results,
        "theoretical_bounds": estimate_mmidr_bounds(original_text, rewritten_text),
        # "stability_analysis": analyze_stability(original_text),
        # "information_structure": analyze_information_structure(
        #     original_text, rewritten_text
        # )
    }    
    return extended_results

def print_extended_results(results):
    """打印扩展分析结果"""
    # 打印原有结果
    print_results(results)
    
    # 打印理论界限
    print("\n理论界限分析:")
    bounds = results["theoretical_bounds"]
    print(f"下界: {bounds['lower_bound']:.4f}")
    print(f"上界: {bounds['upper_bound']:.4f}")
    print(f"界限间隔: {bounds['bound_gap']:.4f}")
    
    # 打印稳定性分析
    print("\n稳定性分析:")
    for result in results["stability_analysis"]:
        print(f"\n扰动比例: {result['perturbation_ratio']:.3f}")
        print(f"平均分数变化: {result['mean_score_change']:.4f}")
        print(f"标准差: {result['std_score_change']:.4f}")
        print(f"相对敏感度: {result['relative_sensitivity']:.4f}")
    
    # 打印信息结构分析
    print("\n信息结构分析:")
    for k, v in results["information_structure"].items():
        if v is not None:
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: N/A")

def main():
    while True:
        text = input("请输入要分析的文本（输入'quit'退出）：")
        if text.lower() == 'quit':
            break
        
        try:
            print("开始多尺度分析和扩展分析...")
            results = analyze_text_extended(text)
            print_extended_results(results)
        except Exception as e:
            print(f"分析过程中出现错误: {str(e)}")
        
        print("\n")

if __name__ == "__main__":
    main()