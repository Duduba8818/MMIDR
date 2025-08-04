import numpy as np
import torch
from transformers import GPT2Tokenizer
import math
import requests
import json
from typing import Dict, Any, List
from tqdm import tqdm

class MMIDRDetector:
    def __init__(self):
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
    def call_ollama_api(self, prompt: str, text: str, temperature: float = 0) -> str:
        """调用Ollama API重写文本"""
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
            
    def calculate_mutual_information_at_scale(self, 
                                            text1: str, 
                                            text2: str, 
                                            scale: int) -> float:
        """在特定尺度τ上计算互信息"""
        tokens1 = torch.tensor(self.tokenizer.encode(text1), device=self.device)
        tokens2 = torch.tensor(self.tokenizer.encode(text2), device=self.device)
        
        # 根据尺度τ划分文本
        chunks1 = [tokens1[i:i+scale] for i in range(0, len(tokens1)-scale+1)]
        chunks2 = [tokens2[i:i+scale] for i in range(0, len(tokens2)-scale+1)]
        
        joint_dist = torch.zeros((len(self.tokenizer), len(self.tokenizer)), 
                               device=self.device)
        
        for chunk1, chunk2 in zip(chunks1, chunks2):
            for t1, t2 in zip(chunk1, chunk2):
                joint_dist[t1, t2] += 1
                
        joint_dist += 1e-10
        joint_dist /= joint_dist.sum()
        
        p_x = joint_dist.sum(dim=1)
        p_y = joint_dist.sum(dim=0)
        
        m = 0.5 * (p_x + p_y)
        js_div = 0.5 * (torch.sum(p_x * torch.log2(p_x / m)) + 
                       torch.sum(p_y * torch.log2(p_y / m)))
        
        return js_div.item()
        
    def calculate_entropy(self, text: str) -> float:
        """计算文本的熵"""
        tokens = torch.tensor(self.tokenizer.encode(text), device=self.device)
        unique, counts = torch.unique(tokens, return_counts=True)
        probs = counts.float() / len(tokens)
        return -(probs * torch.log2(probs)).sum().item()
        
    def compute_full_mmidr(self, 
                          text: str, 
                          num_scales: int = 10, 
                          num_iterations: int = 5) -> Dict[str, Any]:
        """计算完整的MMIDR分析结果"""
        all_mi_values = []
        all_entropies = []
        
        for _ in tqdm(range(num_iterations), desc="Rewriting iterations"):
            # 生成重写文本
            rewritten = self.call_ollama_api(
                "Please rewrite the following text while maintaining its main ideas:",
                text,
                temperature=0.7
            )
            
            # 多尺度分析
            scale_mi = []
            for scale in range(1, num_scales + 1):
                mi = self.calculate_mutual_information_at_scale(text, rewritten, scale)
                scale_mi.append(mi)
                
            all_mi_values.append(scale_mi)
            
            # 计算熵
            entropy_orig = self.calculate_entropy(text)
            entropy_gen = self.calculate_entropy(rewritten)
            all_entropies.append({
                'original': entropy_orig,
                'generated': entropy_gen
            })
            
        # 计算平均结果
        avg_results = {
            'mmidr_by_scale': np.mean(all_mi_values, axis=0).tolist(),
            'mmidr_mean': float(np.mean(all_mi_values)),
            'avg_entropy_original': np.mean([e['original'] for e in all_entropies]),
            'avg_entropy_generated': np.mean([e['generated'] for e in all_entropies])
        }
        
        return avg_results
        
    def simple_analysis(self, text: str) -> Dict[str, Any]:
        """简化版分析 - 只进行一次重写"""
        # 生成重写文本
        generated_text = self.call_ollama_api(
            "Please write a text similar to the topic and content below. " 
            "Maintain the same length as the text given you.",
            text,
            temperature=0
        )
        
        # 计算整体互信息
        mi = self.calculate_mutual_information_at_scale(text, generated_text, 
                                                      len(self.tokenizer.encode(text)))
        
        # 计算熵
        entropy_orig = self.calculate_entropy(text)
        entropy_gen = self.calculate_entropy(generated_text)
        
        return {
            "mcmis_c": mi,
            "entropy_original": entropy_orig,
            "entropy_generated": entropy_gen,
            "generated_text": generated_text
        }

def main():
    detector = MMIDRDetector()
    
    while True:
        text = input("请输入要分析的文本（输入'quit'退出）：")
        if text.lower() == 'quit':
            break
            
        try:
            print("\n1. 完整MMIDR分析")
            print("2. 简化分析(单次重写)")
            choice = input("请选择分析方式(1/2): ")
            
            if choice == '1':
                print("\n执行完整MMIDR分析...")
                results = detector.compute_full_mmidr(text)
                print("\n分析结果:")
                print(f"MMIDR平均值: {results['mmidr_mean']:.4f}")
                print(f"平均原文熵: {results['avg_entropy_original']:.4f}")
                print(f"平均生成文本熵: {results['avg_entropy_generated']:.4f}")
                print("\nMMIDR在不同尺度上的值:")
                for scale, value in enumerate(results['mmidr_by_scale'], 1):
                    print(f"尺度 {scale}: {value:.4f}")
                    
            else:
                print("\n执行简化分析...")
                results = detector.simple_analysis(text)
                print("\n分析结果:")
                print(f"MCMIS+C分数: {results['mcmis_c']:.4f}")
                print(f"原文熵: {results['entropy_original']:.4f}")
                print(f"生成文本熵: {results['entropy_generated']:.4f}")
                print("\n生成的文本:")
                print(results['generated_text'])
                
        except Exception as e:
            print(f"分析过程中出现错误: {str(e)}")
            
        print("\n")

if __name__ == "__main__":
    main()