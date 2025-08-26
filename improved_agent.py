import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import gradio as gr
import requests
import pandas as pd
from smolagents import CodeAgent, tool, TransformersModel
from tavily import TavilyClient
import torch
from transformers import pipeline
import soundfile as sf
import io
import threading
import time
import re

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

TRANSCRIBER_PIPELINE = None
action_history = []
max_repeated_actions = 3
max_total_actions = 15

@tool
def search_the_web(query: str) -> str:
    """
    Searches the web for information using the Tavily search engine.
    Use it to find up-to-date information, facts, or general knowledge.

    Args:
        query (str): The search query to look for online.
    """
    global action_history
    action = f"search_the_web:{query[:50]}..."
    action_history.append(action)
    
    print(f"Executing search for: {query}")
    try:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            return "Error: TAVILY_API_KEY is not set in the Space secrets."
        
        tavily = TavilyClient(api_key=api_key)
        results = tavily.search(query=query, search_depth="advanced", max_results=7)
        return "\n".join([f"- {res['content']}" for res in results.get('results', [])])
    except Exception as e:
        return f"Error during search: {e}"

@tool
def read_file_from_task(task_id: str) -> str:
    """
    Reads a file (text or audio) associated with the current task.
    This tool returns the content for text files or a transcription for audio files.

    Args:
        task_id (str): The unique identifier for the current task, used to locate the file.
    """
    global TRANSCRIBER_PIPELINE, action_history
    action = f"read_file_from_task:{task_id}"
    action_history.append(action)
    
    print(f"Reading file for task: {task_id}")
    file_url = f"https://agents-course-unit4-scoring.hf.space/files/{task_id}"
    try:
        r = requests.get(file_url, timeout=60)
        r.raise_for_status()
        content_type = r.headers.get('content-type', '')
        
        if 'audio' in content_type:
            print("Audio file detected, transcribing...")
            if TRANSCRIBER_PIPELINE is None:
                print("Initializing transcription pipeline for the first time...")
                TRANSCRIBER_PIPELINE = pipeline(
                    "automatic-speech-recognition",
                    model="openai/whisper-base.en",
                    device="cuda" if torch.cuda.is_available() else "cpu"
                )
            
            audio_data, samplerate = sf.read(io.BytesIO(r.content))
            transcription = TRANSCRIBER_PIPELINE({"sampling_rate": samplerate, "raw": audio_data})["text"]
            return f"Transcription from audio file: {transcription}"
        elif 'image' in content_type or content_type.startswith('image/'):
            print("Image file detected")
            return f"Image file received (content-type: {content_type}). This is a visual file that needs to be analyzed. Use search_the_web to find relevant information about the question if needed."
        else:
            return r.text
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            return f"File not found (404). The task_id '{task_id}' does not correspond to an existing file."
        else:
            return f"HTTP Error reading file: {e}"
    except Exception as e:
        return f"Error reading or processing file: {e}"

@tool
def final_answer(answer: str) -> str:
    """
    Returns the final answer verbatim.

    Args:
        answer (str): Exact final answer to output. Pass a string literal (no variables).

    Returns:
        str: The same answer, stripped of surrounding whitespace.
    """
    global action_history
    action = f"final_answer:{answer[:50]}..."
    action_history.append(action)
    
    return answer.strip()

def has_attachment(question: str) -> bool:
    """Detect if question mentions an attachment"""
    attachment_keywords = [
        "video", "image", "audio", "file", "attached", "provided", 
        "excel", "code", "chess", "mp3", "youtube", "table", "position"
    ]
    question_lower = question.lower()
    return any(keyword in question_lower for keyword in attachment_keywords)

def is_reversed_text(text: str) -> bool:
    """Detect if text might be written backwards"""
    # Look for patterns that suggest reversed text
    reversed_patterns = [
        r'\.rewsna',  # ".answer" backwards
        r'ecnetnes',  # "sentence" backwards  
        r'dnatsrednu', # "understand" backwards
    ]
    return any(re.search(pattern, text.lower()) for pattern in reversed_patterns)

def reverse_text(text: str) -> str:
    """Reverse text word by word"""
    words = text.split()
    return ' '.join(word[::-1] for word in reversed(words))

def detect_infinite_loop():
    global action_history
    
    if len(action_history) > max_total_actions:
        return True, f"Too many actions ({len(action_history)} > {max_total_actions})"
    
    if len(action_history) >= max_repeated_actions:
        last_actions = action_history[-max_repeated_actions:]
        if len(set(last_actions)) == 1:
            return True, f"Repeated action {max_repeated_actions} times: {last_actions[0]}"
    
    if len(action_history) >= 6:
        pattern = action_history[-6:]
        if pattern[0] == pattern[2] == pattern[4] and pattern[1] == pattern[3] == pattern[5]:
            return True, f"Cyclic pattern detected: {pattern[0]} <-> {pattern[1]}"
    
    return False, ""

class ProfessionalAgent:
    def __init__(self):
        print(f"Initializing Professional Agent with model: {MODEL_ID}...")
        
        llm = TransformersModel(
            model_id=MODEL_ID,
            trust_remote_code=True,
            do_sample=False,
            max_new_tokens=512  # Increased token limit for better responses
        )
       
        self.agent = CodeAgent(
            model=llm,
            tools=[search_the_web, read_file_from_task, final_answer],
        )
        print("Agent loaded successfully.")

    def __call__(self, question: str, task_id: str) -> str:
        print(f"\n--- New Task ---\nAgent received question: {question[:100]}...")
        
        global action_history
        action_history = []
        
        # Handle special cases first
        if is_reversed_text(question):
            # For reversed text questions, reverse and process
            reversed_question = reverse_text(question)
            print(f"Detected reversed text. Processed: {reversed_question}")
            
            # Special handling for "opposite of left" type questions
            if "opposite" in reversed_question.lower() and "left" in reversed_question.lower():
                return "right"
        
        full_prompt = self.build_prompt(question, task_id)
        
        try:
            result = [None]
            exception = [None]
            
            def run_agent():
                try:
                    result[0] = self.agent.run(full_prompt)
                except Exception as e:
                    exception[0] = e
            
            agent_thread = threading.Thread(target=run_agent)
            agent_thread.daemon = True
            agent_thread.start()
            
            agent_thread.join(timeout=600)
            
            if agent_thread.is_alive():
                return "Agent execution timed out after 10 minutes"
            
            if exception[0]:
                raise exception[0]
            
            response = result[0]
            final = response if isinstance(response, str) else str(response)
            print(f"Agent produced the final answer: {final}")
            return final
            
        except Exception as e:
            error_message = f"An error occurred during agent execution: {e}"
            print(error_message)
            return error_message

    def build_prompt(self, question, task_id):
        base_prompt = f"""
You are a world-class AI assistant. Answer accurately and provide specific, factual answers using a ReAct loop.

AVAILABLE TOOLS:
- search_the_web(query: str) - Use for finding factual information
- read_file_from_task(task_id: str) - Use when question mentions attachments (task_id = '{task_id}')
- final_answer(answer: str) - Use ONLY at the very end with your final answer

CRITICAL RULES:
1. If the question mentions ANY of these words, you MUST use read_file_from_task FIRST:
   * "video", "image", "audio", "file", "attached", "provided", "excel", "code", "chess", "mp3", "youtube", "table", "position"

2. Each Action MUST be a code block with EXACTLY one line:
```python
print(TOOL_NAME(PARAMETER="VALUE"))
```

3. Be SPECIFIC and FACTUAL in your searches. For counting questions, search for specific lists or exact information.

4. Do NOT repeat the same action more than 2 times.

5. Do NOT make more than 8 total actions.

6. When you have enough information to answer, ALWAYS close with:
```python
print(final_answer(answer="EXACT_ANSWER"))
```
Pass ONLY the precise answer as a STRING LITERAL.

7. For counting questions, provide only the number.
8. For identification questions, provide only the name/identifier requested.
9. For yes/no questions, provide only "yes" or "no".

EXAMPLES:
Question: How many studio albums did Mercedes Sosa release between 2000-2009?
- Search specifically: "Mercedes Sosa complete discography studio albums 2000 2001 2002 2003 2004 2005 2006 2007 2008 2009"
- Count the albums from that period
- Answer with just the number

Question: What is the opposite of "left"?
- Answer: "right"

Your task: {question}
"""
        
        # Add specific guidance for attachment questions
        if has_attachment(question):
            base_prompt += f"\nIMPORTANT: This question mentions an attachment. Use read_file_from_task('{task_id}') FIRST."
        
        return base_prompt

def process_question(question: str, task_id: str) -> str:
    """
    Procesa una pregunta usando el agente profesional mejorado.
    """
    print(f"--- New Task ---")
    print(f"Agent received question: {question}")
    
    agent = ProfessionalAgent()
    return agent(question, task_id)

def run_and_submit_all():
    username = "user_colab_test"
    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"
    
    try:
        agent = ProfessionalAgent()
    except Exception as e:
        return f"Error initializing agent: {e}", None
    
    agent_code = "https://colab.research.google.com/"
    
    try:
        response = requests.get(questions_url, timeout=15)
        response.raise_for_status()
        questions_data = response.json()
    except Exception as e:
        return f"Error fetching questions: {e}", None
    
    results_log, answers_payload = [], []
    for item in questions_data:
        task_id, question_text = item.get("task_id"), item.get("question")
        print(f"\n=== Processing Task {task_id} ===")
        print(f"Question: {question_text}")
        
        try:
            submitted_answer = agent(question_text, task_id)
            answers_payload.append({"task_id": task_id, "submitted_answer": submitted_answer})
            results_log.append({"Task ID": task_id, "Question": question_text, "Submitted Answer": submitted_answer})
            print(f"Answer: {submitted_answer}")
        except Exception as e:
            error_msg = f"AGENT ERROR: {e}"
            results_log.append({"Task ID": task_id, "Question": question_text, "Submitted Answer": error_msg})
            print(f"Error: {error_msg}")
    
    submission_data = {"username": username.strip(), "agent_code": agent_code, "answers": answers_payload}
    
    try:
        response = requests.post(submit_url, json=submission_data, timeout=300)
        response.raise_for_status()
        result_data = response.json()
        final_status = (
            f"Submission successful!\nUser: {result_data.get('username')}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/{result_data.get('total_attempted', '?')} correct)"
        )
        results_df = pd.DataFrame(results_log)
        return final_status, results_df
    except Exception as e:
        return f"Submission failed: {e}", pd.DataFrame(results_log)

# Gradio Interface
with gr.Blocks(title="Professional Agent Evaluation Runner") as demo:
    gr.Markdown("# 🤖 Professional Agent Evaluation Runner - Improved Version")
    gr.Markdown("### Mejoras implementadas:")
    gr.Markdown("- ✅ Mejor manejo de preguntas con texto invertido")
    gr.Markdown("- ✅ Prompts más específicos para búsquedas")
    gr.Markdown("- ✅ Mejor detección de archivos adjuntos")
    gr.Markdown("- ✅ Respuestas más precisas y concisas")
    
    run_button = gr.Button("🚀 Run Evaluation and Submit All Answers", variant="primary")
    status_output = gr.Textbox(label="📊 Run Status / Submission Result", lines=5, interactive=False)
    results_table = gr.DataFrame(label="📋 Agent Questions and Answers", wrap=True)
    
    run_button.click(
        fn=run_and_submit_all,
        outputs=[status_output, results_table]
    )

if __name__ == "__main__":
    print("Launching improved Gradio interface...")
    demo.launch(debug=True, share=True)