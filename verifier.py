import json
import os
import sys
import time
import argparse
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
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

try:
    from google import genai
    from google.genai import types
except ImportError:
    log.error("Please install google-genai: pip install google-genai")
    sys.exit(1)

try:
    from sentence_transformers import SentenceTransformer, util
except ImportError:
    log.error("Please install sentence-transformers: pip install sentence-transformers")
    sys.exit(1)

# ──────────────────────────────────────────────────────────────────────
# Constants & Configuration
# ──────────────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
RATE_LIMIT_DELAY = 5.0  # Respect 15 RPM limits

# Group 15 QA pairs per API request to avoid hitting the 20 requests/day limit
BATCH_SIZE = 15 

# Load Sentence Transformer for Similarity Check
log.info("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
log.info("Model loaded successfully.")

# ──────────────────────────────────────────────────────────────────────
# Gemini Verification
# ──────────────────────────────────────────────────────────────────────
SYSTEM_INSTRUCTION = """
You are an expert fact-checker.
Your job is to read source passages and proposed question-answer pairs.
Determine if the answers are fully supported by their passages.
Do not rely on outside knowledge.
"""

PROMPT_TEMPLATE = """
Below are several Question-Answer pairs along with their Source Passage.

{batch_text}

Task:
For EACH QA pair, determine:
1. Is the answer fully supported by the passage?
2. Quote the exact supporting evidence from the passage.
3. Confidence score (0-100).

Return a valid JSON array of objects, one for each QA pair, in the EXACT same order they were provided.
[
  {{
    "qa_index": 0,
    "supported": true,
    "evidence": "...",
    "confidence": 95
  }},
  {{
    "qa_index": 1,
    "supported": false,
    "evidence": "...",
    "confidence": 100
  }}
]
"""

def verify_batch_with_gemini(client, batch, model_name="gemini-3.5-flash", retries=3):
    batch_text_blocks = []
    for idx, row in enumerate(batch):
        passage = row.get("source_passage", "")
        question = row.get("question", "")
        answer = row.get("answer", "")
        block = f"--- QA Pair {idx} ---\nPassage:\n{passage}\n\nQuestion: {question}\nAnswer: {answer}\n"
        batch_text_blocks.append(block)
        
    batch_text = "\n".join(batch_text_blocks)
    prompt = PROMPT_TEMPLATE.format(batch_text=batch_text)
    
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.0, # Zero temperature for strict verification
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
            
            if elapsed < RATE_LIMIT_DELAY:
                time.sleep(RATE_LIMIT_DELAY - elapsed)
                
            try:
                results = json.loads(response.text)
                if not isinstance(results, list):
                    results = [results]
                return results
            except json.JSONDecodeError:
                log.warning("Failed to parse Gemini JSON response. Retrying...")
                
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "quota" in err_str:
                sleep_time = (attempt + 1) * 10
                log.warning(f"Gemini Rate limit hit. Sleeping {sleep_time}s...")
                time.sleep(sleep_time)
            else:
                log.error(f"Gemini error: {e}")
                time.sleep(RATE_LIMIT_DELAY)
                
    return None

# ──────────────────────────────────────────────────────────────────────
# Main Processing Logic
# ──────────────────────────────────────────────────────────────────────
def run_verification(input_path: Path, output_path: Path, limit: int = None):
    if not input_path.exists():
        log.error(f"Input file not found: {input_path}")
        sys.exit(1)
        
    with open(input_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
        
    if limit:
        log.info(f"Limiting verification to first {limit} rows.")
        dataset = dataset[:limit]
        
    if not GEMINI_API_KEY:
        log.error("GEMINI_API_KEY environment variable not set. Please set it in .env")
        sys.exit(1)
        
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    
    # Split dataset into batches
    batches = [dataset[i:i + BATCH_SIZE] for i in range(0, len(dataset), BATCH_SIZE)]
    log.info(f"Split {len(dataset)} QA pairs into {len(batches)} API request batches.")
    
    verified_dataset = []
    accepted_question_embeddings = []
    
    for i, batch in enumerate(batches):
        log.info(f"Verifying Batch {i+1}/{len(batches)}...")
        
        # 1. Gemini Verification (Batch)
        verification_results = verify_batch_with_gemini(gemini_client, batch, model_name="gemini-3.5-flash")
        
        if not verification_results:
            log.warning("Verification failed for this batch (API issues). Skipping batch.")
            continue
            
        # Map results to rows
        for idx, row in enumerate(batch):
            # Try to find corresponding result
            res = next((item for item in verification_results if item.get("qa_index") == idx), None)
            
            if not res:
                # Fallback to index mapping if LLM failed to output qa_index
                if idx < len(verification_results):
                    res = verification_results[idx]
                else:
                    log.warning(f"Missing Gemini output for QA index {idx}. Skipping.")
                    continue
                    
            supported = res.get("supported", False)
            confidence = res.get("confidence", 0)
            evidence = res.get("evidence", "")
            answer = row.get("answer", "")
            
            # Condition 1: Must be supported and confidence >= 90
            if not supported or confidence < 90:
                log.info(f" QA {idx} Rejected: Supported={supported}, Confidence={confidence}")
                continue
                
            # 2. Similarity Verification (Sentence Transformers - Local, no limits!)
            emb_answer = sentence_model.encode(answer)
            emb_evidence = sentence_model.encode(evidence)
            similarity = util.cos_sim(emb_answer, emb_evidence).item()
            
            # Condition 2: Similarity >= 0.35
            if similarity < 0.35:
                log.info(f" QA {idx} Rejected: Similarity={similarity:.4f} is below 0.35 threshold.")
                continue
                
            # 3. Deduplication Check (Semantic Similarity on Question)
            emb_question = sentence_model.encode(row.get("question", ""))
            is_duplicate = False
            for accepted_emb in accepted_question_embeddings:
                q_sim = util.cos_sim(emb_question, accepted_emb).item()
                if q_sim > 0.85:
                    is_duplicate = True
                    log.info(f" QA {idx} Rejected: Duplicate question detected (Similarity={q_sim:.4f}).")
                    break
                    
            if is_duplicate:
                continue
                
            # Add to our accepted embeddings cache
            accepted_question_embeddings.append(emb_question)
                
            log.info(f" QA {idx} Accepted: Confidence={confidence}, Similarity={similarity:.4f}")
            
            # Add metadata and keep row
            row["verification"] = {
                "gemini_is_supported": supported,
                "gemini_confidence": confidence,
                "gemini_evidence": evidence,
                "similarity_score": round(similarity, 4)
            }
            
            verified_dataset.append(row)
            
        # Save incrementally after each batch
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(verified_dataset, f, indent=2, ensure_ascii=False)
            
    log.info(f"Verification complete. Retained {len(verified_dataset)} passed pairs to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Verify QA dataset using Gemini and Sentence Transformers")
    parser.add_argument("--input", default="qa_dataset.json", help="Input QA dataset JSON")
    parser.add_argument("--output", default="qa_verified_dataset.json", help="Output verified dataset JSON")
    parser.add_argument("--limit", type=int, default=None, help="Process only N rows")
    
    args = parser.parse_args()
    run_verification(Path(args.input), Path(args.output), args.limit)

if __name__ == "__main__":
    main()
