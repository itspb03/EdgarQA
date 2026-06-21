import requests
import json
import os

API_URL = "https://api-inference.huggingface.co/models/facebook/bart-large-mnli"
headers = {"Authorization": f"Bearer {os.environ.get('HF_API_TOKEN', '')}"}

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()

# Test zero-shot
res1 = query({
    "inputs": "NVIDIA makes GPUs.",
    "parameters": {"candidate_labels": ["NVIDIA builds hardware."]}
})
print("Zero Shot:", res1)

# Test raw NLI format (Premise </s></s> Hypothesis)
res2 = query({
    "inputs": "NVIDIA makes GPUs.</s></s>The answer to the question is: NVIDIA builds hardware."
})
print("Raw NLI:", res2)
