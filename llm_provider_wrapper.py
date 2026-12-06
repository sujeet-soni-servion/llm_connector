import json
from abc import ABC, abstractmethod
from typing import Optional
import requests

class BaseLLMConnector(ABC):
    @abstractmethod
    def get_llm_response(self, prompt:str) -> str:
        "return the response as per the provider model"

class OllamaConnector(BaseLLMConnector):
    def __init__(self, model:str = "gemma4", base_url: str = "http://localhost:11434"):
        self.model=model
        self.base_url=base_url
        self.api_key="ollama"

    def get_llm_response(self, prompt):
        response=requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [{ "role": "user", "content": prompt}],
                "stream": False,
                "format": "json",
                "options": { "temperature": 1.0}
            },                        
        )

        response.raise_for_status()
        return response.json()["message"]["content"]


CONNECTORS={
    "ollama": OllamaConnector,
    #"claude": ClaudeConnector,
    #"openai": OpenAIConnector,
}

class LLMWrapper:
    def __init__(self, provider:str):
        if provider not in CONNECTORS:
            raise ValueError(f"Unknown provider {provider}, please select from {list(CONNECTORS)}")
        self.connector=CONNECTORS[provider]()

    def get_response(self, prompt:str) -> str:
        return self.connector.get_llm_response(prompt)

    def validate_llm_response(self, resp: str, validators: list) -> Optional[dict]:
        try:
            data = json.loads(resp)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or any(key not in data for key in validators):
            return None
        return data

    def retry(self, prompt: str, validators: list, max_retries: int = 3) -> Optional[dict]:
        for attempt in range(1, max_retries + 1):
            try:
                resp = self.get_response(prompt)
            except requests.RequestException as error:
                print(f"attempt {attempt}: request failed: {error}")
                continue
            data = self.validate_llm_response(resp, validators)
            if data is not None:
                return data
            print(f"attempt {attempt}: invalid response: {resp!r}")
        return None


if __name__ == '__main__':
    wrapper= LLMWrapper('ollama')
    prompt = (
        "Classify this customer message. Reply with JSON only, using exactly these keys: "
        '"feeling" (happy, sad, angry, tired, scared, excited, confused, surprised, lonely, nervous or confident) and "summary" (one short sentence).\n\n'
        "Message: Over the moon!"
    )
    result= wrapper.retry(prompt, ['feeling', 'summary'])
    print(result)
