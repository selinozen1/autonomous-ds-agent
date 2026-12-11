import re
import os
import time
import json
import google.generativeai as genai
from openai import OpenAI, RateLimitError
from dotenv import load_dotenv

load_dotenv()

#llmle konuşma ve kod üretme
class BaseAgent:
    def __init__(self, name: str, role_description: str, model: str = "gpt-4o"):
        self.name = name
        self.role_description = role_description
        self.model = model
        
        # Configure OpenAI
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Configure Google Gemini
        google_key = os.getenv("GOOGLE_API_KEY")
        if google_key:
            genai.configure(api_key=google_key)
        self.google_model = None
        if "gemini" in model.lower():
            full_model_name = model if model.startswith("models/") else f"models/{model}"
            self.google_model = genai.GenerativeModel(full_model_name)

    def query_llm(self, messages, response_format=None, temperature=0.7, max_retries=5):
        """
        Wrapper for chat completions with exponential backoff retry logic.
        Supports both OpenAI and Google Gemini with automatic OpenAI fallback.
        """
        if self.google_model:
            # Gemini Path
            prompt = ""
            for m in messages:
                role = "User" if m["role"] == "user" else "System" if m["role"] == "system" else "Assistant"
                prompt += f"{role}: {m['content']}\n"
            
            for attempt in range(max_retries):
                try:
                    response = self.google_model.generate_content(
                        prompt,
                        generation_config=genai.types.GenerationConfig(
                            temperature=temperature
                        )
                    )
                    # Wrap in a structure similar to OpenAI's response for compatibility
                    class MockChoice:
                        def __init__(self, content):
                            class MockMessage:
                                def __init__(self, content):
                                    self.content = content
                            self.message = MockMessage(content)
                    class MockResponse:
                        def __init__(self, content):
                            self.choices = [MockChoice(content)]
                    
                    return MockResponse(response.text)
                except Exception as e:
                    err_str = str(e).lower()
                    if attempt == max_retries - 1:
                        print(f"[BaseAgent] Gemini API fully exhausted or failed. Falling back to OpenAI (gpt-4o) to prevent pipeline crash...")
                        break
                    
                    if "429" in err_str or "quota" in err_str or "exhausted" in err_str or "limit" in err_str:
                        wait_time = 15
                        print(f"[BaseAgent] Gemini Rate/Quota Limit hit (Attempt {attempt+1}/{max_retries}). Sleeping {wait_time}s...")
                    else:
                        wait_time = (2 ** attempt) * 5
                        print(f"[BaseAgent] Gemini Error: {e}. Waiting {wait_time}s...")
                    time.sleep(wait_time)

        # OpenAI Path (either direct or fallback)
        for attempt in range(max_retries):
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o" if self.google_model else self.model,
                    messages=messages,
                    response_format=response_format,
                    temperature=temperature,
                    timeout=45.0
                )
                return response
            except RateLimitError as e:
                if 'insufficient_quota' in str(e) or attempt == max_retries - 1:
                    raise e
                wait_time = (2 ** attempt) * 5
                print(f"[BaseAgent] OpenAI Rate limit hit. Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait_time)
            except Exception as e:
                print(f"[BaseAgent] Unexpected OpenAI error: {e}")
                raise e
        return None

    def generate_code(self, prompt: str) -> str:
        """
        Queries the LLM and extracts the Python code block from the response.
        """
        system_prompt = f"You are {self.name}, an AI assistant specialized in data science.\nRole: {self.role_description}\n" \
                        "You must write pure Python code to accomplish the user's task. " \
                        "Ensure the code is complete, includes all necessary imports (e.g. import pandas as pd, import numpy as np), and does not require user input. " \
                        "Output the code in a markdown block, like so:\n```python\n# your code here\n```"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

        response = self.query_llm(messages, temperature=0.2)
        if response is None:
            return ""
        
        reply = response.choices[0].message.content  #llmin verdiği cevap döner
        return self._extract_code(reply)  #python kodu çıkarılır
    
    def _extract_code(self, text: str) -> str:  #kod blokları ayrılır
        match = re.search(r"```python\s+(.*?)\s+```", text, re.DOTALL)  
        if match:
            return match.group(1)  #kod
        return text
