import json
import os
import sys
import time
import argparse
import logging
from pathlib import Path

try:
    from google import genai
    from google.genai import types
except ImportError:
    print("Please install google-genai: pip install google-genai")
    sys.exit(1)

from dotenv import load_dotenv
load_dotenv()

# ──────────────────────────────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Configuration & Constants
# ──────────────────────────────────────────────────────────────────────
BATCH_WORD_THRESHOLD = 3000
MAX_CHUNKS_PER_BATCH = 15

# Gemini Free Tier limit is 15 requests per minute.
RATE_LIMIT_DELAY = 5.0  

SYSTEM_INSTRUCTION = """
You are an expert financial analyst and data scientist building a high-quality evaluation dataset for an AI system.
Your goal is to read text passages (chunks) from an SEC 10-K filing and create evaluation questions.
The questions MUST be answerable ONLY using the provided text.
"""

PROMPT_TEMPLATE = """
Given the following text passages (chunks) extracted from an SEC 10-K filing:

{chunks_text}

Task:
Generate at least {num_questions} high-quality question-answer pair(s) based *only* on the provided text.
Ensure questions are distributed across the provided chunks if possible. Dont mention the chunk_id in the question or answer.

For each question, provide:
1. "question": The question text.
2. "answer": The ground truth answer.
3. "question_type": Categorize the question type into exactly one of: "fact extraction", "numeric calculation", "comparison", "multi-step reasoning".
4. "difficulty": Estimate the difficulty: "easy", "medium", or "hard".
5. "chunk_id": The EXACT ID of the chunk that contains the answer.

Return a valid JSON array of objects matching this structure:
[
  {{
    "question": "string",
    "answer": "string",
    "question_type": "string",
    "difficulty": "string",
    "chunk_id": "string"
  }}
]
"""

# ──────────────────────────────────────────────────────────────────────
# Gemini API Integration
# ──────────────────────────────────────────────────────────────────────
def get_gemini_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        log.error("GEMINI_API_KEY environment variable is not set.")
        sys.exit(1)
        
    return genai.Client(api_key=api_key)

def generate_qa_for_batch(client, batch, model_name="gemini-2.5-flash", retries=3):
    total_words = sum(c.get("word_count", 0) for c in batch)
    has_numeric = any(c.get("has_numeric_data", False) for c in batch)
    
    # Format the chunks into the prompt
    chunks_text_blocks = []
    for c in batch:
        chunks_text_blocks.append(f"--- Chunk ID: {c.get('chunk_id')} ---\n{c.get('text', '')}\n")
    
    chunks_text = "\n".join(chunks_text_blocks)
    
    # Determine how many questions to generate based on batch density
    # Generate ~1 question per chunk, maybe more if dense/numeric
    num_questions = len(batch)
    if total_words > 250 and has_numeric:
        num_questions = max(len(batch), 3) # If we have 1 large chunk, generate 3. If 5 small, generate 5.
        
    prompt = PROMPT_TEMPLATE.format(chunks_text=chunks_text, num_questions=num_questions)
    
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.2, # Low temperature for factual QA generation
        system_instruction=SYSTEM_INSTRUCTION
    )
    
    for attempt in range(retries):
        try:
            start_time = time.time()
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config
            )
            elapsed = time.time() - start_time
            
            # Rate limiting enforcement for free tier (ensure at least 4.2s passes between calls)
            if elapsed < RATE_LIMIT_DELAY:
                time.sleep(RATE_LIMIT_DELAY - elapsed)
                
            try:
                qa_pairs = json.loads(response.text)
                if not isinstance(qa_pairs, list):
                    qa_pairs = [qa_pairs]
                return qa_pairs
            except json.JSONDecodeError:
                log.warning(f"Failed to parse JSON response for batch. Retrying...")
                
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "quota" in err_str or "too many requests" in err_str:
                sleep_time = (attempt + 1) * 10
                log.warning(f"Rate limit hit. Sleeping for {sleep_time}s before retry {attempt + 1}/{retries}...")
                time.sleep(sleep_time)
            else:
                log.error(f"Error generating QA for batch: {e}")
                time.sleep(RATE_LIMIT_DELAY) # Sleep anyway to respect limits on other errors
                
    log.error(f"Failed to generate QA for batch after {retries} retries.")
    return []

# ──────────────────────────────────────────────────────────────────────
# Main Processing
# ──────────────────────────────────────────────────────────────────────
def process_chunks(input_path: Path, output_path: Path, limit: int = None):
    if not input_path.exists():
        log.error(f"Input file not found: {input_path}")
        sys.exit(1)
        
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    chunks = data.get("chunks", [])
    if not chunks:
        log.error("No chunks found in the input file.")
        sys.exit(1)
        
    if limit:
        log.info(f"Limiting processing to the first {limit} chunks for testing.")
        chunks = chunks[:limit]
        
    log.info(f"Initializing Gemini Client... (Processing {len(chunks)} chunks)")
    client = get_gemini_client()
    
    # --- Batching Logic ---
    batches = []
    current_batch = []
    current_words = 0
    for chunk in chunks:
        current_batch.append(chunk)
        current_words += chunk.get("word_count", 0)
        
        if current_words >= BATCH_WORD_THRESHOLD or len(current_batch) >= MAX_CHUNKS_PER_BATCH:
            batches.append(current_batch)
            current_batch = []
            current_words = 0
            
    if current_batch:
        batches.append(current_batch)
        
    log.info(f"Grouped {len(chunks)} chunks into {len(batches)} API request batches.")
    
    # Create a quick lookup for chunks by chunk_id
    chunk_lookup = {c.get("chunk_id"): c for c in chunks}
    
    dataset = []
    
    for i, batch in enumerate(batches):
        batch_ids = [c.get('chunk_id')[:6] for c in batch]
        log.info(f"Processing batch {i+1}/{len(batches)} (Chunks: {','.join(batch_ids)})...")
        qa_pairs = generate_qa_for_batch(client, batch)
        
        # Enrich the QA pairs with the source metadata
        for qa in qa_pairs:
            # Ensure required keys exist
            if not isinstance(qa, dict):
                continue
                
            ans_chunk_id = qa.get("chunk_id")
            original_chunk = chunk_lookup.get(ans_chunk_id)
            
            # Fallback to the first chunk in the batch if the LLM Hallucinated the ID
            if not original_chunk:
                original_chunk = batch[0]
                
            dataset_row = {
                "question": qa.get("question", ""),
                "answer": qa.get("answer", ""),
                "question_type": qa.get("question_type", "fact extraction"),
                "difficulty": qa.get("difficulty", "medium"),
                "source_passage": original_chunk.get("text", ""),
                "source_metadata": {
                    "chunk_id": original_chunk.get("chunk_id"),
                    "company": original_chunk.get("company"),
                    "item_number": original_chunk.get("item_number")
                }
            }
            dataset.append(dataset_row)
            
    # Save the generated dataset
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
        
    log.info(f"Successfully generated {len(dataset)} QA pairs.")
    log.info(f"Dataset saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Generate QA dataset from SEC 10-K chunks using Gemini API")
    parser.add_argument("--input", default="chunks.json", help="Input JSON file with chunks")
    parser.add_argument("--output", default="qa_dataset.json", help="Output JSON dataset file")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N chunks (for testing)")
    
    args = parser.parse_args()
    
    process_chunks(Path(args.input), Path(args.output), args.limit)

if __name__ == "__main__":
    main()
