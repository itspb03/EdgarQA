import json
import csv
import argparse
import logging
from pathlib import Path
from sentence_transformers import SentenceTransformer, util

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

def create_csv(input_json: Path, output_csv: Path, similarity_threshold: float = 0.85):
    if not input_json.exists():
        log.error(f"Input file not found: {input_json}")
        return

    with open(input_json, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    log.info(f"Loaded {len(dataset)} verified QA pairs from {input_json}")
    log.info("Loading SentenceTransformer model for Deduplication...")
    sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

    accepted_rows = []
    accepted_embeddings = []

    for row in dataset:
        question = row.get("question", "")
        
        # Deduplication Check
        emb_question = sentence_model.encode(question)
        is_duplicate = False
        
        for accepted_emb in accepted_embeddings:
            sim = util.cos_sim(emb_question, accepted_emb).item()
            if sim > similarity_threshold:
                is_duplicate = True
                log.info(f"Filtered Duplicate: '{question}' (Similarity: {sim:.2f})")
                break
                
        if is_duplicate:
            continue
            
        # Add to accepted
        accepted_embeddings.append(emb_question)
        accepted_rows.append(row)

    log.info(f"Deduplication complete. Retained {len(accepted_rows)} unique QA pairs.")
    
    if len(accepted_rows) < 100:
        log.warning(f"Only {len(accepted_rows)} pairs remaining. Goal was at least 100.")
    else:
        log.info(f"Goal Met: {len(accepted_rows)} pairs >= 100!")

    # Write to CSV
    headers = [
        "Question", 
        "Ground truth answer", 
        "Source passage (exact text supporting the answer)", 
        "Question type", 
        "Difficulty estimate"
    ]
    
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        
        for row in accepted_rows:
            # Extract evidence from verification metadata if available, else fallback to full passage
            evidence = row.get("source_passage", "")
            verification = row.get("verification", {})
            if verification and "gemini_evidence" in verification:
                evidence = verification.get("gemini_evidence")
                
            writer.writerow([
                row.get("question", ""),
                row.get("answer", ""),
                evidence,
                row.get("question_type", ""),
                row.get("difficulty", "")
            ])
            
    log.info(f"Successfully saved clean dataset to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export QA dataset to CSV with semantic deduplication")
    parser.add_argument("--input", default="qa_verified_dataset.json", help="Input JSON dataset")
    parser.add_argument("--output", default="final_qa_dataset.csv", help="Output CSV file")
    parser.add_argument("--threshold", type=float, default=0.85, help="Cosine similarity threshold for deduplication")
    args = parser.parse_args()
    
    create_csv(Path(args.input), Path(args.output), args.threshold)
