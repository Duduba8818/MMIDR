import json
import requests
import time
from pathlib import Path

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
        "model": "llama2",
        "prompt": f"{prompt}\n{text}",
        "stream": False,
        "temperature": temperature
    }
    
    try:
        response = requests.post(url, json=data)
        response.raise_for_status()
        return json.loads(response.text)['response']
    except requests.exceptions.RequestException as e:
        raise Exception(f"API调用失败: {str(e)}")

def generate_with_ollama(text):
    """
    使用Ollama生成类似的文本
    """
    prompt = "Please write a text similar to the topic and content below. Maintain the same length as the text given you."
    return call_ollama_api(prompt, text, temperature=0)

def process_json_file(input_file, output_file):
    """
    处理JSON文件，为每个条目生成新文本并保存为指定格式
    
    参数:
    input_file (str): 输入JSON文件路径
    output_file (str): 输出JSON文件路径
    """
    try:
        # 读取JSON文件
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 存储生成的新数据
        new_data = []
        
        # 处理每个条目
        for item in data:
            if 'text' in item:
                try:
                    # 生成新文本
                    generated_text = generate_with_ollama(item['text'])
                    # 创建新的数据条目
                    new_item = {
                        "text": generated_text,
                        "label": "1"
                    }
                    new_data.append(new_item)
                    print(f"成功生成新文本")
                    # 添加延迟以避免API限制
                    time.sleep(1)
                except Exception as e:
                    print(f"处理文本时出错: {str(e)}")
            else:
                print(f"警告: 条目中没有找到'text'字段: {item}")
        
        # 保存新格式的JSON
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(new_data, f, ensure_ascii=False, indent=2)
        
        print(f"处理完成! 生成了 {len(new_data)} 条新数据")
        print(f"结果已保存到: {output_file}")
        
    except json.JSONDecodeError as e:
        print(f"JSON解析错误: {str(e)}")
    except Exception as e:
        print(f"处理文件时出错: {str(e)}")

def main():
    # 设置输入输出文件路径
    input_file = "./dataset.json"  # 替换为你的输入文件路径
    output_file = "./output.json"  # 替换为你想要的输出文件路径
    
    if not Path(input_file).exists():
        print(f"错误: 输入文件 '{input_file}' 不存在!")
        return
    
    print(f"开始处理文件: {input_file}")
    process_json_file(input_file, output_file)

if __name__ == "__main__":
    main()