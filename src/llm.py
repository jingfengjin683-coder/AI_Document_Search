import json
from urllib.request import Request, urlopen
from urllib.error import URLError

def generate_answer(prompt, model="gemma3:1b"):
    url = "http://localhost:11434/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.2}}
    data = json.dumps(payload).encode("utf-8")
    request = Request(url, data=data, headers={"Content-Type": "application/json"}, method='POST')
    try:
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
    except URLError as error:
        raise RuntimeError("Cannot connect to Ollama.") from error
    return result["response"]