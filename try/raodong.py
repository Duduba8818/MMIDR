import numpy as np
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
from transformers import GPT2Tokenizer, AutoModelForCausalLM
import torch
import math
import requests
import json


tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
print(f"Using device: {device}")

def call_ollama_api(prompt, text, temperature=0):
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
    prompt = "Please write a text similar to the topic and content below. Maintain the same length as the text given you."
    return call_ollama_api(prompt, text, temperature=0)

def calculate_mutual_information(text1, text2):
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
    tokens = torch.tensor(tokenizer.encode(text), device=device)
    unique, counts = torch.unique(tokens, return_counts=True)
    probs = counts.float() / len(tokens)
    return -(probs * torch.log2(probs)).sum().item()

def split_text_by_sentences(text, scale):
    sentences = text.split('.')  
    sentences = [s.strip() for s in sentences if s.strip()]
    num_sentences = len(sentences)
    split_point = int(num_sentences * scale)
    selected_sentences = sentences[:split_point]
    return '. '.join(selected_sentences) + '.'

def calculate_mmidr_for_scale(text, scale, num_iterations=3):
    current_text = split_text_by_sentences(text, scale)
    scale_mi_scores = []
    
    for _ in range(num_iterations):
        rewritten_text = generate_with_ollama(current_text)
        mi = calculate_mutual_information(current_text, rewritten_text)
        scale_mi_scores.append(mi)
    
    return np.mean(scale_mi_scores)

def analyze_text(original_text):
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

def semantic_token_perturbation(tokens, ratio, model, k=5):
    """基于语义相似性的token替换扰动"""
    perturbed_tokens = tokens.clone()
    n_perturb = max(1, int(len(tokens) * ratio))
    

    with torch.no_grad():
        logits = model(perturbed_tokens.unsqueeze(0)).logits

        topk_tokens = torch.topk(logits[0], k, dim=-1).indices
    
  
    perturb_positions = np.random.choice(
        len(tokens), n_perturb, replace=False
    )
    
    for pos in perturb_positions:

        similar_tokens = topk_tokens[pos]
        new_token = similar_tokens[np.random.randint(0, k)]
        perturbed_tokens[pos] = new_token
        
    return perturbed_tokens

def analyze_stability(text, perturbation_ratios=[ 0.3]):

    tokens = torch.tensor(tokenizer.encode(text), device=device)
    base_score = calculate_mmidr_for_scale(text, 1.0)
    
    stability_results = []
    
    for ratio in perturbation_ratios:
        perturbed_scores = []
        for _ in range(3):  

            perturbed_tokens = semantic_token_perturbation(tokens, ratio, model)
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



    



def analyze_text_extended(original_text):

    
    extended_results = {


        "stability_analysis": analyze_stability(original_text)

    }
    
    return extended_results



def print_extended_results(results):

    

    
    print("\n稳定性分析:")
    for result in results.get("stability_analysis", []):
        print(f"\n扰动比例: {result['perturbation_ratio']:.3f}")
        print(f"平均分数变化: {result['mean_score_change']:.4f}")
        print(f"标准差: {result['std_score_change']:.4f}")
        print(f"相对敏感度: {result['relative_sensitivity']:.4f}")
    


def main():
    while True:
        text = input("请输入要分析的文本（输入'quit'退出）：")
        if text.lower() == 'quit':
            break
        
        try:
            print("开始...")
            results = analyze_text_extended(text)
            print_extended_results(results)
        except Exception as e:
            print(f"分析过程中出现错误: {str(e)}")
        
        print("\n")

if __name__ == "__main__":
    main()