import requests
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# 下载必要的 NLTK 数据
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('punkt_tab')

def call_ollama_api(prompt, text):
    """
    Call the Ollama API to rewrite text.
    """
    url = "http://localhost:11434/api/generate"
    data = {
        "model": "llama3.1",
        "prompt": f"{prompt}\n{text}",
        "stream": False
    }
    response = requests.post(url, json=data)
    if response.status_code == 200:
        return json.loads(response.text)['response']
    else:
        raise Exception(f"API call failed with status code {response.status_code}")

def preprocess_text(text):
    # 分词
    tokens = word_tokenize(text.lower())
    # 移除停用词
    stop_words = set(stopwords.words('english'))
    tokens = [token for token in tokens if token not in stop_words]
    return ' '.join(tokens)

def calculate_similarity(text1, text2):
    # 预处理文本
    text1 = preprocess_text(text1)
    text2 = preprocess_text(text2)
    
    # 创建 TF-IDF 向量
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([text1, text2])
    
    # 计算余弦相似度
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return similarity

def invariance_feature(text, prompts):
    features = []
    for prompt in prompts:
        rewritten = call_ollama_api(prompt, text)
        similarity = calculate_similarity(text, rewritten)
        features.append(similarity)
        print(f"Invariance - Prompt: {prompt}")
        print(f"Original: {text}")
        print(f"Rewritten: {rewritten}")
        print(f"Similarity: {similarity:.4f}")
        print("-" * 50)
    return sum(features) / len(features)

def equivariance_feature(text, transform_prompt, inverse_prompt):
    transformed = call_ollama_api(transform_prompt, text)
    rewritten = call_ollama_api("Rewrite this:", transformed)
    inverse_transformed = call_ollama_api(inverse_prompt, rewritten)
    similarity = calculate_similarity(text, inverse_transformed)
    print(f"Equivariance")
    print(f"Original: {text}")
    print(f"Transformed: {transformed}")
    print(f"Rewritten: {rewritten}")
    print(f"Inverse Transformed: {inverse_transformed}")
    print(f"Similarity: {similarity:.4f}")
    print("-" * 50)
    return similarity

def uncertainty_feature(text, prompt, num_rewrites=5):
    rewrites = [call_ollama_api(prompt, text) for _ in range(num_rewrites)]
    similarities = [calculate_similarity(text, rewrite) for rewrite in rewrites]
    uncertainty = sum(abs(s - sum(similarities)/len(similarities)) for s in similarities) / len(similarities)
    print(f"Uncertainty")
    print(f"Original: {text}")
    for i, rewrite in enumerate(rewrites):
        print(f"Rewrite {i+1}: {rewrite}")
        print(f"Similarity: {similarities[i]:.4f}")
    print(f"Uncertainty: {uncertainty:.4f}")
    print("-" * 50)
    return uncertainty

def analyze_text(text, invariance_prompts, transform_prompt, inverse_prompt, uncertainty_prompt):
    inv_feature = invariance_feature(text, invariance_prompts)
    eq_feature = equivariance_feature(text, transform_prompt, inverse_prompt)
    unc_feature = uncertainty_feature(text, uncertainty_prompt)
    
    print(f"Invariance Feature: {inv_feature:.4f}")
    print(f"Equivariance Feature: {eq_feature:.4f}")
    print(f"Uncertainty Feature: {unc_feature:.4f}")
    
    return inv_feature, eq_feature, unc_feature

# 主程序
invariance_prompts = [
    "Rewrite this text while maintaining its core meaning:",
    "Paraphrase the following content in a different style:",
    "Express the same idea using different words:"
]
transform_prompt = "Write this in the opposite meaning:"
inverse_prompt = "Write this in the opposite meaning:"
uncertainty_prompt = "Rewrite this text:"

while True:
    text = input("Enter the text to analyze (or 'quit' to exit): ")
    if text.lower() == 'quit':
        break
    
    try:
        inv, eq, unc = analyze_text(text, invariance_prompts, transform_prompt, inverse_prompt, uncertainty_prompt)
        print("\nAnalysis Results:")
        print(f"Invariance: {inv:.4f} (Higher value suggests more AI-like)")
        print(f"Equivariance: {eq:.4f} (Higher value suggests more AI-like)")
        print(f"Uncertainty: {unc:.4f} (Lower value suggests more AI-like)")
        print("\nInterpretation:")
        if inv > 0.8 and eq > 0.7 and unc < 0.1:
            print("This text shows characteristics more typical of AI-generated content.")
        elif inv < 0.7 or unc > 0.2:
            print("This text shows characteristics more typical of human-written content.")
        else:
            print("The nature of this text is ambiguous and requires further analysis.")
    except Exception as e:
        print(f"An error occurred: {e}")
    
    print("=" * 80)