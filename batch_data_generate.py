import json
import random
import time
from typing import List, Dict
import requests
from pathlib import Path

class OllamaDataGenerator:
    def __init__(self, output_file: str = "./generated_data.json"):
        self.output_file = output_file
        self.existing_data = self.load_existing_data()
        self.used_topics = set()
        
    def load_existing_data(self) -> List[Dict]:
        if Path(self.output_file).exists():
            with open(self.output_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []

    def save_data(self, data: Dict):
        self.existing_data.append(data)
        with open(self.output_file, 'w', encoding='utf-8') as f:
            json.dump(self.existing_data, f, ensure_ascii=False, indent=2)

    def generate_topic(self) -> str:
        topics = {
            "Technology": [
                "artificial intelligence ethics", "blockchain applications", "quantum computing",
                "5G networks", "autonomous vehicles", "virtual reality", "augmented reality",
                "cybersecurity", "cloud computing", "robotics", "edge computing",
                "Internet of Things", "machine learning", "data privacy", "digital transformation",
                "biometric authentication", "smart homes", "wearable technology"
            ],
            "Science": [
                "space exploration", "climate change", "biotechnology", "neuroscience",
                "renewable energy", "marine biology", "particle physics", "gene editing",
                "astronomy", "nanotechnology", "stem cell research", "evolutionary biology",
                "quantum mechanics", "environmental science", "molecular biology",
                "artificial photosynthesis", "fusion energy", "biodiversity"
            ],
            "Culture": [
                "modern art movements", "film industry trends", "music evolution",
                "literary traditions", "cultural heritage", "fashion history", "digital art",
                "street culture", "food traditions", "pop culture", "subcultures",
                "cultural diversity", "indigenous cultures", "cultural appropriation",
                "digital culture", "gaming culture", "social media culture"
            ],
            "Society": [
                "education reform", "healthcare systems", "urbanization", "environmental protection",
                "social welfare", "aging population", "employment trends", "gender equality",
                "immigration", "mental health", "work-life balance", "digital divide",
                "social justice", "community development", "public health", "social mobility",
                "youth culture", "generational differences"
            ],
            "Business": [
                "digital economy", "sharing economy", "fintech innovations", "global trade",
                "startup ecosystem", "consumer behavior", "sustainable business",
                "e-commerce trends", "remote work", "digital marketing", "cryptocurrency",
                "business ethics", "corporate sustainability", "innovation management",
                "entrepreneurship", "supply chain management"
            ],
            "Sports": [
                "professional athletics", "extreme sports", "sports technology",
                "Olympic games", "sports medicine", "esports", "sports psychology",
                "team dynamics", "sports analytics", "athletic training", "sports history",
                "sports management", "sports economics", "fan culture"
            ],
            "Health": [
                "preventive medicine", "mental wellness", "nutrition science", "fitness trends",
                "alternative medicine", "medical technology", "public health policies",
                "aging research", "sleep science", "pandemic response", "genetic medicine",
                "digital health", "personalized medicine", "health equity"
            ],
            "Environment": [
                "sustainable development", "conservation efforts", "renewable resources",
                "waste management", "ocean conservation", "air quality", "forest preservation",
                "wildlife protection", "green technology", "circular economy",
                "environmental policy", "climate adaptation", "sustainable agriculture"
            ],
            "Psychology": [
                "cognitive behavior", "emotional intelligence", "child development",
                "personality theory", "social psychology", "behavioral economics",
                "psychological resilience", "mental processes", "learning theory",
                "memory research", "consciousness studies", "psychological disorders"
            ],
            "Innovation": [
                "breakthrough technologies", "innovation methods", "creative problem-solving",
                "design thinking", "future trends", "technological disruption",
                "innovation ecosystems", "research and development", "intellectual property",
                "innovation policy", "social innovation", "sustainable innovation"
            ]
        }
        
        while True:
            domain = random.choice(list(topics.keys()))
            topic = random.choice(topics[domain])
            topic_key = f"{domain}:{topic}"
            
            if topic_key not in self.used_topics:
                self.used_topics.add(topic_key)
                return topic

    def call_ollama_api(self, prompt: str, temperature=0) -> str:
        url = "http://localhost:11434/api/generate"
        data = {
            "model": "llama2",
            "prompt": prompt,
            "stream": False,
            "temperature": temperature
        }
        try:
            response = requests.post(url, json=data)
            if response.status_code == 200:
                return json.loads(response.text)['response']
            else:
                raise Exception(f"API call failed with status code {response.status_code}")
        except Exception as e:
            print(f"Ollama API error: {str(e)}")
            return ""

    def generate_data(self, count: int = 1000):
        current_count = len(self.existing_data)
        while current_count < count:
            topic = self.generate_topic()
            prompt = f"Write a 150-word text about {topic}. Be informative, engaging, and natural in your writing style."
            
            generated_text = self.call_ollama_api(prompt)
            if generated_text:
                data = {
                    "text": generated_text.strip(),
                    "label": str(random.randint(0, 1))
                }
                self.save_data(data)
                current_count += 1
                print(f"Generated {current_count}/{count} entries")
                
                time.sleep(1)

def main():
    generator = OllamaDataGenerator()
    generator.generate_data(1000)

if __name__ == "__main__":
    main()