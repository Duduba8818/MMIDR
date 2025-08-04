import torch
from torch.utils.data import Dataset, DataLoader
import json
from tqdm import tqdm
import numpy as np
from typing import List, Dict
import concurrent.futures
from functools import partial
import requests
import math
from transformers import GPT2Tokenizer, AutoModelForCausalLM
import traceback

class TextDetectionDataset(Dataset):
    def __init__(self, data_path: str):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'text': item['text'],
            'label': item['label']
        }

class TextDetector:
    def __init__(self, batch_size=1, num_workers=4, threshold=0.6, num_iterations=3):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.threshold = threshold
        self.num_iterations = num_iterations
        
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.model = AutoModelForCausalLM.from_pretrained("gpt2").to(self.device)
        print(f"Using device: {self.device}")

    def call_ollama_api(self, prompt: str, text: str, temperature=0) -> str:
        """调用Ollama API生成文本"""
        url = "http://localhost:11434/api/generate"
        data = {
            "model": "llama2",
            "prompt": f"{prompt}\n{text}",
            "stream": False,
            "temperature": temperature
        }
        try:
            response = requests.post(url, json=data)
            if response.status_code == 200:
                return json.loads(response.text)['response']
            else:
                raise Exception(f"API调用失败，状态码 {response.status_code}")
        except Exception as e:
            print(f"Ollama API调用错误: {str(e)}")
            return text  # 出错时返回原文本

    def generate_with_ollama(self, text: str) -> str:
        """使用Ollama生成相似文本"""
        prompt = "Please write a text similar to the topic and content below. Maintain the same length as the text given you."
        return self.call_ollama_api(prompt, text, temperature=0)

    def calculate_mutual_information(self, text1: str, text2: str) -> float:
        """计算互信息"""
        try:
            tokens1 = torch.tensor(self.tokenizer.encode(text1), device=self.device)
            tokens2 = torch.tensor(self.tokenizer.encode(text2), device=self.device)
            
            joint_dist = torch.zeros((len(self.tokenizer), len(self.tokenizer)), device=self.device)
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
        except Exception as e:
            print(f"互信息计算错误: {str(e)}")
            return float('inf')

    def calculate_entropy(self, text: str) -> float:
        """计算文本熵"""
        try:
            tokens = torch.tensor(self.tokenizer.encode(text), device=self.device)
            unique, counts = torch.unique(tokens, return_counts=True)
            probs = counts.float() / len(tokens)
            return -(probs * torch.log2(probs)).sum().item()
        except Exception as e:
            print(f"熵计算错误: {str(e)}")
            return float('inf')

    def split_text_by_sentences(self, text: str, scale: float) -> str:
        """按比例分割文本"""
        try:
            sentences = text.split('.')  
            sentences = [s.strip() for s in sentences if s.strip()]
            num_sentences = len(sentences)
            split_point = max(1, int(num_sentences * scale))
            selected_sentences = sentences[:split_point]
            return '. '.join(selected_sentences) + '.'
        except Exception as e:
            print(f"文本分割错误: {str(e)}")
            return text

    def calculate_mmidr_for_scale(self, text: str, scale: float) -> float:
        """计算特定尺度的MMIDR分数"""
        try:
            current_text = self.split_text_by_sentences(text, scale)
            scale_mi_scores = []
            
            for _ in range(self.num_iterations):
                rewritten_text = self.generate_with_ollama(current_text)
                if rewritten_text and rewritten_text.strip():
                    mi = self.calculate_mutual_information(current_text, rewritten_text)
                    scale_mi_scores.append(mi)
            
            return np.mean(scale_mi_scores) if scale_mi_scores else float('inf')
        except Exception as e:
            print(f"MMIDR计算错误: {str(e)}")
            return float('inf')

    def process_single_text(self, text: str) -> Dict:
        """处理单个文本并返回完整的分析结果"""
        try:
            if not text or not isinstance(text, str):
                raise ValueError("无效的文本输入")
                
            # 计算原始文本熵
            entropy = self.calculate_entropy(text)
            
            # 计算MMIDR分数 (使用1.0作为默认scale)
            mmidr_score = self.calculate_mmidr_for_scale(text, scale=1.0)
            print("mmidr_score",mmidr_score)
            
            return {
                'entropy': entropy,
                'mmidr_score': mmidr_score,
                'prediction': 1 if mmidr_score > self.threshold else 0
            }
        except Exception as e:
            print(f"文本处理错误: {str(e)}")
            return {
                'entropy': float('inf'),
                'mmidr_score': float('inf'),
                'prediction': 0
            }

    def process_batch(self, batch: List[Dict]) -> List[Dict]:
        """处理一批数据并返回预测结果"""
        results = []
        
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                futures = []
                for item in batch:
                    if isinstance(item, dict) and 'text' in item:
                        futures.append(executor.submit(self.process_single_text, item['text']))
                
                results = [future.result() for future in futures]
        except Exception as e:
            print(f"批处理错误: {str(e)}")
            
        return results if results else [{'entropy': float('inf'), 'mmidr_score': float('inf'), 'prediction': 0}]

    def evaluate(self, data_path: str) -> Dict:
        """评估整个数据集"""
        try:
            dataset = TextDetectionDataset(data_path)
            dataloader = DataLoader(
                dataset, 
                batch_size=self.batch_size,
                num_workers=0,
                shuffle=False
            )
            
            all_predictions = []
            all_labels = []
            all_entropies = []
            all_mmidr_scores = []
            
            for batch in tqdm(dataloader, desc="Evaluating"):
                texts = batch['text']
                labels = batch['label']
                
                if isinstance(texts, str):
                    texts = [texts]
                    labels = [labels]
                
                batch_results = self.process_batch([{'text': t} for t in texts])
                
                all_predictions.extend([r['prediction'] for r in batch_results])
                all_labels.extend([int(l) for l in labels])
                all_entropies.extend([r['entropy'] for r in batch_results])
                all_mmidr_scores.extend([r['mmidr_score'] for r in batch_results])
            
            # 计算指标
            correct = sum(pred == label for pred, label in zip(all_predictions, all_labels))
            accuracy = correct / len(all_predictions) if all_predictions else 0
            
            return {
                'accuracy': accuracy,
                'predictions': all_predictions,
                'labels': all_labels,
                'entropies': all_entropies,
                'mmidr_scores': all_mmidr_scores,
                'average_entropy': np.mean(all_entropies) if all_entropies else 0,
                'average_mmidr': np.mean(all_mmidr_scores) if all_mmidr_scores else 0
            }
        except Exception as e:
            print(f"评估错误: {str(e)}")
            traceback.print_exc()
            return {
                'accuracy': 0,
                'predictions': [],
                'labels': [],
                'entropies': [],
                'mmidr_scores': [],
                'average_entropy': 0,
                'average_mmidr': 0
            }




def check_data_format(data_path: str):
    """检查数据格式是否正确"""
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            print(f"数据类型: {type(data)}")
            print(f"数据长度: {len(data)}")
            print(f"第一条数据: {data[0]}")
            print(f"数据字段: {list(data[0].keys())}")
            
            for idx, item in enumerate(data):
                if not isinstance(item, dict) or 'text' not in item or 'label' not in item:
                    print(f"错误: 索引 {idx} 的数据格式不正确")
                    print(f"数据内容: {item}")
                    return False
                if not isinstance(item['text'], str):
                    print(f"错误: 索引 {idx} 的text字段不是字符串")
                    return False
        return True
    except Exception as e:
        print(f"数据格式检查错误: {str(e)}")
        return False

def main():
    # 配置参数
    data_path = 'dataset.json'  
    batch_size = 1
    num_workers = 4
    threshold = 0.6
    num_iterations = 3
    
 
    print("检查数据格式...")
    if not check_data_format(data_path):
        print("数据格式错误，请检查数据文件")
        return
        

    detector = TextDetector(
        batch_size=batch_size,
        num_workers=num_workers,
        threshold=threshold,
        num_iterations=num_iterations
    )
    
    try:
      
        results = detector.evaluate(data_path)
        
       
        print("\n====== 评估结果 ======")
        print(f"准确率: {results['accuracy']:.4f}")
        print(f"平均熵: {results['average_entropy']:.4f}")
        print(f"平均MMIDR分数: {results['average_mmidr']:.4f}")
        
       
        true_positives = sum(1 for p, l in zip(results['predictions'], results['labels']) if p == 1 and l == 1)
        true_negatives = sum(1 for p, l in zip(results['predictions'], results['labels']) if p == 0 and l == 0)
        false_positives = sum(1 for p, l in zip(results['predictions'], results['labels']) if p == 1 and l == 0)
        false_negatives = sum(1 for p, l in zip(results['predictions'], results['labels']) if p == 0 and l == 1)
        
        print("\n====== 详细指标 ======")
        print(f"True Positives: {true_positives}")
        print(f"True Negatives: {true_negatives}")
        print(f"False Positives: {false_positives}")
        print(f"False Negatives: {false_negatives}")
        
   
        with open('evaluation_results.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
            
    except Exception as e:
        print(f"评估失败: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()