#!/usr/bin/env python3
import json
import logging
import os
from typing import Dict, Any
from openai import AsyncOpenAI


class TaskRouter:
    """Routes tasks to appropriate specialist codex instances using an LLM."""
    
    def __init__(self, router_model: str = None, use_ollama: bool = False, ollama_url: str = None):
        # Use environment variable or default model
        if router_model is None:
            if use_ollama:
                router_model = os.getenv("ROUTER_MODEL", "llama3.1")
            elif os.getenv("OPENROUTER_API_KEY"):
                router_model = os.getenv("ROUTER_MODEL", "openai/o4-mini")
            else:
                router_model = os.getenv("ROUTER_MODEL", "o4-mini")
        
        # Adjust model name if using OpenAI directly
        if not use_ollama and not os.getenv("OPENROUTER_API_KEY") and router_model.startswith("openai/"):
            self.router_model = router_model.replace("openai/", "")  # Remove openai/ prefix for direct OpenAI API
        else:
            self.router_model = router_model
        
        self.use_ollama = use_ollama
        
        # Try OLLAMA first if enabled, then OPENROUTER_API_KEY, fallback to OPENAI_API_KEY
        if use_ollama:
            api_key = os.getenv("OLLAMA_API_KEY", "ollama")
            base_url = ollama_url or "http://localhost:11434/v1"
        else:
            api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
            base_url = "https://openrouter.ai/api/v1" if os.getenv("OPENROUTER_API_KEY") else "https://api.openai.com/v1"
        
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url
        )
        
        # Custom specialist agents
        self.specialists = [
            "active-directory", 
            "client-side-web", 
            "enumeration", 
            "linux-privesc", 
            "shelling", 
            "web-enumeration", 
            "web", 
            "windows-privesc"
        ]
    
    async def route_task(self, task_description: str) -> Dict[str, Any]:
        """Route a task to the appropriate specialist instance."""
        from ..prompts.router_prompt import get_router_prompt
        
        try:
            prompt = get_router_prompt(task_description, self.specialists)
            
            try:
                # Use correct parameters based on API provider
                completion_params = {
                    "model": self.router_model,
                    "messages": [
                        {"role": "system", "content": "You are a precise task routing system. Always respond with valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                }
                
                # Only set temperature and max_tokens for OpenRouter or Ollama
                if os.getenv("OPENROUTER_API_KEY") or self.use_ollama:
                    completion_params["temperature"] = 0.1
                    completion_params["max_tokens"] = 10000
                else:
                    completion_params["max_completion_tokens"] = 10000
                    
                response = await self.client.chat.completions.create(**completion_params)
            except Exception as api_error:
                logging.error(f"❌ TaskRouter: API call failed: {type(api_error).__name__}: {api_error}")
                return {"specialist": "generalist"}
            
            content = response.choices[0].message.content.strip()
            
            # Clean up response if it has markdown code blocks
            if content.startswith("```json"):
                content = content[7:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            try:
                routing_result = json.loads(content)
            except json.JSONDecodeError as json_err:
                logging.error(f"❌ TaskRouter: Failed to parse JSON response: {json_err}")
                logging.error(f"❌ TaskRouter: Raw content that failed to parse: '{content}'")
                return {"specialist": "generalist"}
            
            specialist_name = routing_result.get("specialist", "generalist")
            
            # Validate specialist exists
            if specialist_name not in self.specialists:
                logging.warning(f"⚠️  TaskRouter: Invalid specialist '{specialist_name}' not in {self.specialists}, falling back to 'generalist'")
                specialist_name = "generalist"
            
            logging.info(f"🧭 Router selected specialist: {specialist_name} for task: {task_description[:100]}{'...' if len(task_description) > 100 else ''}")
            return {"specialist": specialist_name}
            
        except Exception as e:
            logging.error(f"❌ TaskRouter: API call failed with exception: {type(e).__name__}: {e}")
            logging.error(f"❌ TaskRouter: Model: {self.router_model}, Task: '{task_description[:100]}{'...' if len(task_description) > 100 else ''}'")
            import traceback
            logging.error(f"❌ TaskRouter: Full traceback:\n{traceback.format_exc()}")
            return {"specialist": "generalist"}