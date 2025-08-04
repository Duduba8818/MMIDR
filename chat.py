import requests
import json

def call_ollama_api(prompt, text, temperature=0):
    """
    Call the Ollama API to generate text based on a prompt.
    
    Args:
    prompt (str): The prompt to guide text generation.
    text (str): The initial text to complete (can be empty).
    temperature (float): The temperature for text generation (default: 0).
    
    Returns:
    str: The generated text.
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
        raise Exception(f"API call failed with status code {response.status_code}")

def main():
    while True:
        prompt = input("Enter your prompt (or 'quit' to exit): ")
        if prompt.lower() == 'quit':
            break
        
        initial_text = input("Enter initial text (or press Enter for none): ")
        
        try:
            generated_text = call_ollama_api(prompt, initial_text)
            print("\nGenerated text:")
            print(generated_text)
            print("\n" + "="*50 + "\n")
        except Exception as e:
            print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()