from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import numpy as np
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
from transformers import GPT2Tokenizer
import torch
import math
import requests
import json

app = FastAPI()

# 初始化分词器
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# 检查是否有可用的GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class TextInput(BaseModel):
    text: str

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

def calculate_mcmis_c(original_text, continuation):
    return calculate_mutual_information(original_text, continuation)

def analyze_text(original_text, generated_text):
    mcmis_c = calculate_mcmis_c(original_text, generated_text)
    print("mcmis_c",mcmis_c)
    return {
        "MMIDR": mcmis_c
    }

@app.post("/analyze_text/")
async def analyze_text_api(input_data: TextInput):
    try:
        generated_text = generate_with_ollama(input_data.text)
        results = analyze_text(input_data.text, generated_text)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Text Analysis App</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                line-height: 1.6;
                color: #333;
                max-width: 800px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f4f4f4;
            }
            h1 {
                color: #2c3e50;
                text-align: center;
            }
            #input-container {
                background-color: white;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 0 10px rgba(0,0,0,0.1);
            }
            textarea {
                width: 100%;
                height: 150px;
                margin-bottom: 10px;
                padding: 10px;
                border: 1px solid #ddd;
                border-radius: 4px;
                resize: vertical;
            }
            button {
                display: block;
                width: 100%;
                padding: 10px;
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 4px;
                cursor: pointer;
                font-size: 16px;
            }
            button:hover {
                background-color: #2980b9;
            }
            #result {
                margin-top: 20px;
                background-color: white;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 0 10px rgba(0,0,0,0.1);
                text-align: center;
            }
            .score {
                font-size: 24px;
                font-weight: bold;
                color: #2c3e50;
            }
            #loading {
                display: none;
                text-align: center;
                margin-top: 20px;
            }
        </style>
    </head>
    <body>
        <h1>Text Analysis App</h1>
        <div id="input-container">
            <textarea id="text-input" placeholder="Enter your text here..."></textarea>
            <button onclick="analyzeText()">Analyze Text</button>
        </div>
        <div id="loading">Analyzing...</div>
        <div id="result"></div>

        <script>
            async function analyzeText() {
                const text = document.getElementById('text-input').value;
                const resultDiv = document.getElementById('result');
                const loadingDiv = document.getElementById('loading');

                if (!text) {
                    alert('Please enter some text to analyze.');
                    return;
                }

                loadingDiv.style.display = 'block';
                resultDiv.innerHTML = '';

                try {
                    const response = await fetch('/analyze_text/', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ text: text }),
                    });

                    if (!response.ok) {
                        throw new Error(`HTTP error! status: ${response.status}`);
                    }

                    const data = await response.json();
                    resultDiv.innerHTML = `<h2>Analysis Result</h2><p>MMIDR Score: <span class="score">${data.MMIDR.toFixed(4)}</span></p>`;
                } catch (error) {
                    resultDiv.innerHTML = `<p>An error occurred: ${error.message}</p>`;
                } finally {
                    loadingDiv.style.display = 'none';
                }
            }
        </script>
    </body>
    </html>
    """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)