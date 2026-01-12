"""
LLM Handler Module

This module integrates with Language Models to generate answers.
Supports both HuggingFace API and Ollama (local).

Libraries Used:
- huggingface_hub: For HuggingFace Inference API
- requests: For Ollama API calls

Purpose: Generate natural language answers from retrieved context
"""

import logging
import os
import requests
from typing import Optional
from huggingface_hub import InferenceClient

logger = logging.getLogger(__name__)


class LLMHandler:
    """
    Handles LLM integration for answer generation.
    
    Two options:
    1. HuggingFace API: Uses HF's free inference API
    2. Ollama: Local LLM (requires Ollama installation)
    
    The LLM receives:
    - Retrieved context (relevant chunks)
    - User's question
    
    It generates:
    - Natural language answer based on context
    """
    
    def __init__(self, provider: str = "huggingface", **kwargs):
        """
        Initialize LLM handler.
        
        Args:
            provider: "huggingface" or "ollama"
            **kwargs: Provider-specific configuration
        """
        self.provider = provider.lower()
        
        if self.provider == "huggingface":
            self._init_huggingface(**kwargs)
        elif self.provider == "ollama":
            self._init_ollama(**kwargs)
        else:
            raise ValueError(f"Unknown provider: {provider}")
        
        logger.info(f"LLM Handler initialized with provider: {self.provider}")
    
    def _init_huggingface(self, **kwargs):
        """Initialize HuggingFace Inference API."""
        api_key = kwargs.get('api_key') or os.getenv('HUGGINGFACE_API_KEY')
        if not api_key:
            logger.warning("No HuggingFace API key found. Set HUGGINGFACE_API_KEY environment variable.")
            logger.warning("Get free API key at: https://huggingface.co/settings/tokens")
        
        self.model = kwargs.get('model', 'mistralai/Mistral-7B-Instruct-v0.2')
        self.client = InferenceClient(token=api_key)
        
        logger.info(f"Using HuggingFace model: {self.model}")
    
    def _init_ollama(self, **kwargs):
        """Initialize Ollama (local LLM)."""
        self.model = kwargs.get('model', 'llama2')
        self.base_url = kwargs.get('base_url', 'http://localhost:11434')
        
        # Check if Ollama is running
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=2)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                logger.info(f"Ollama is running. Available models: {model_names}")
                if self.model not in model_names:
                    logger.warning(f"Model '{self.model}' not found. Install with: ollama pull {self.model}")
            else:
                logger.warning("Ollama server is not responding properly")
        except Exception as e:
            logger.warning(f"Could not connect to Ollama: {e}")
            logger.warning("Make sure Ollama is installed and running: https://ollama.ai")
    
    def generate_answer(self, question: str, context: str, max_tokens: int = 500) -> str:
        """
        Generate an answer using the LLM.
        
        Args:
            question: User's question
            context: Retrieved context from documents
            max_tokens: Maximum length of generated answer
            
        Returns:
            Generated answer string
        """
        # Create prompt
        prompt = self._create_prompt(question, context)
        
        try:
            if self.provider == "huggingface":
                return self._generate_huggingface(prompt, max_tokens)
            elif self.provider == "ollama":
                return self._generate_ollama(prompt, max_tokens)
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"Error generating answer: {str(e)}"
    
    def _create_prompt(self, question: str, context: str) -> str:
        """Create a prompt for the LLM."""
        prompt = f"""You are a helpful assistant that answers questions based on provided context.

Context from documents:
{context}

User Question: {question}

Instructions:
- Answer the question based ONLY on the information provided in the context above
- If the context doesn't contain enough information, say "I don't have enough information to answer that question."
- Be concise and specific
- If referring to information, mention the source/page number when available

Answer:"""
        return prompt
    
    def _generate_huggingface(self, prompt: str, max_tokens: int) -> str:
        """Generate using HuggingFace API (Supports Text & Chat)."""
        try:
            # Attempt 1: Try standard text generation
            return self.client.text_generation(
                prompt,
                model=self.model,
                max_new_tokens=max_tokens,
                temperature=0.7,
                top_p=0.95,
                stop=["\n\nUser:", "\n\nContext:"]
            ).strip()
            
        except Exception as e:
            error_msg = str(e).lower()
            # Attempt 2: If model expects chat/conversational task, switch to chat API
            if "conversational" in error_msg or "not supported for task text-generation" in error_msg:
                logger.info("Switching to Chat API for this model...")
                try:
                    messages = [{"role": "user", "content": prompt}]
                    response = self.client.chat_completion(
                        messages,
                        model=self.model,
                        max_tokens=max_tokens,
                        temperature=0.7
                    )
                    return response.choices[0].message.content.strip()
                except Exception as chat_error:
                    logger.error(f"Chat API also failed: {chat_error}")
                    raise chat_error
            
            # If it wasn't a task mismatch, re-raise original error
            logger.error(f"HuggingFace API error: {repr(e)}")
            raise e
    
    def _generate_ollama(self, prompt: str, max_tokens: int) -> str:
        """Generate using Ollama."""
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "num_predict": max_tokens,
                        "temperature": 0.7,
                    }
                },
                timeout=60
            )
            response.raise_for_status()
            result = response.json()
            return result.get('response', '').strip()
        except Exception as e:
            logger.error(f"Ollama API error: {e}")
            raise
    
    def test_connection(self) -> bool:
        """Test if the LLM is accessible."""
        try:
            test_answer = self.generate_answer(
                "What is 2+2?",
                "The sum of 2 and 2 is 4.",
                max_tokens=50
            )
            return len(test_answer) > 0
        except:
            return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with Ollama (if available)
    try:
        handler = LLMHandler(provider="ollama")
        if handler.test_connection():
            print("Ollama connection successful!")
        else:
            print("Ollama connection failed")
    except Exception as e:
        print(f"Error: {e}")
