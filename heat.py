import numpy as np
import torch
from transformers import GPT2Tokenizer
import matplotlib.pyplot as plt
import seaborn as sns


tokenizer = GPT2Tokenizer.from_pretrained("gpt2")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def calculate_mutual_information_matrix(text1, text2):
    """计算两段文字之间的互信息矩阵"""
    tokens1 = torch.tensor(tokenizer.encode(text1), device=device)
    tokens2 = torch.tensor(tokenizer.encode(text2), device=device)
    
   
    joint_dist = torch.zeros((len(tokens1), len(tokens2)), device=device)
    for i, t1 in enumerate(tokens1):
        for j, t2 in enumerate(tokens2):
            joint_dist[i, j] = 1 if t1 == t2 else 0
    
    joint_dist += 1e-10  
    joint_dist /= joint_dist.sum()
    
  
    p_x = joint_dist.sum(dim=1)
    p_y = joint_dist.sum(dim=0)
    
 
    mi_matrix = torch.zeros_like(joint_dist)
    for i in range(len(tokens1)):
        for j in range(len(tokens2)):
            mi_matrix[i, j] = torch.log2(joint_dist[i, j] / (p_x[i] * p_y[j]))
    
    return mi_matrix.cpu().numpy()

def visualize_mutual_information(text1, text2):
    """可视化两段文字之间的互信息"""
    mi_matrix = calculate_mutual_information_matrix(text1, text2)
    
   
    tokens1 = tokenizer.encode(text1)
    tokens2 = tokenizer.encode(text2)
    words1 = tokenizer.convert_ids_to_tokens(tokens1)
    words2 = tokenizer.convert_ids_to_tokens(tokens2)
    
 
    plt.figure(figsize=(12, 10))
    sns.heatmap(mi_matrix, annot=False, cmap="YlOrRd", xticklabels=words2, yticklabels=words1)
    plt.title("Mutual Information Heatmap")
    plt.xlabel("Text 2")
    plt.ylabel("Text 1")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    

    threshold = np.percentile(mi_matrix, 95)  
    high_mi_pairs = []
    for i in range(len(words1)):
        for j in range(len(words2)):
            if mi_matrix[i, j] > threshold:
                high_mi_pairs.append((words1[i], words2[j], mi_matrix[i, j]))
    
    print("高关联的词对:")
    for pair in sorted(high_mi_pairs, key=lambda x: x[2], reverse=True):
        print(f"'{pair[0]}' - '{pair[1]}': {pair[2]:.4f}")


text1 = "Butterflies are often polymorphic, and many species make use of camouflage, mimicry, and aposematism to evade their predators.[4] Some, like the monarch and the painted lady, migrate over long distances. Many butterflies are attacked by parasites or parasitoids, including wasps, protozoans, flies, and other invertebrates, or are preyed upon by other organisms. Some species are pests because in their larval stages they can damage domestic crops or trees; other species are agents of pollination of some plants."
text2 = "Butterflies are renowned for their vibrant colors and graceful flight, but did you know that many species have evolved clever strategies to avoid predators? Polymorphism, camouflage, mimicry, and aposematism are just a few of the techniques used by butterflies to protect themselves from predators. Some species, such as the monarch and painted lady, migrate over long distances, while others rely on their bright colors to warn potential attackers of their distastefulness.However, butterflies are not immune to threats from other organisms. Many are attacked by parasites or parasitoids, including wasps, protozoans, flies, and other invertebrates. Some species are even preyed upon by other animals. While some larval stages of butterflies can be pests, damaging domestic crops or trees, others play a crucial role in pollination of certain plants.Despite these challenges, butterflies continue to fascinate and inspire us with their beauty and diversity. Their intricate patterns and colors are a testament to the incredible complexity of nature, and remind us of the interconnectedness of all living things."

visualize_mutual_information(text1, text2)