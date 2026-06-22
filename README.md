# EdgarQA : SEC 10-K QA Generation Pipeline

An end-to-end, highly scalable pipeline designed to parse complex SEC 10-K financial filings, autonomously generate a diverse set of Question-Answer pairs using Generative AI, rigorously verify them against ground truth evidence, and output a clean, deduplicated dataset.

> **Note:** The sample outputs, heuristics, and evaluation metrics provided in this repository were built and tested using the **NVIDIA Corporation (NVDA) FY2026 10-K Annual Report** as the primary test case. The outputs can be accessed in the sample outputs folder.

## Tech Stack

The pipeline is built using the following core technologies:

*   **Application Interface & Dashboard:**
    *   **[Streamlit](https://streamlit.io/):** Powers the interactive web application, streaming execution logs in real time and facilitating CSV downloads.
*   **Generative AI & LLM Orchestration:**
    *   **[Google Gemini API](https://ai.google.dev/) (`google-genai` SDK):** Generates questions and answers (`gemini-2.5-flash`) and serves as an independent judge for verification (`gemini-3.5-flash`).
    *   **[Pydantic](https://docs.pydantic.dev/):** Enforces structured schema outputs from the Gemini models for reliable, zero-shot QA generation.
*   **Natural Language Processing & Embeddings:**
    *   **[Sentence Transformers](https://www.sbert.net/):** Uses the `all-MiniLM-L6-v2` model locally to compute cosine similarity for semantic validation (cross-checking generated answers against quotes) and semantic deduplication.
*   **Parsing & Structuring:**
    *   **[BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/):** Parses raw HTML components of SEC 10-K filings to perform header-based chunking.
*   **Environment & Utilities:**
    *   **[python-dotenv](https://github.com/theofidry/django-dotenv):** For configuration and API key environment variables.

---

## Setup Instructions

### 1. Installation
Ensure you have Python 3.9+ installed. Create a virtual environment and install the required dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\activate  # On Windows
pip install -r requirements.txt
```

### 2. Environment Variables
Copy `.env.example` to a new file named `.env` and add your Google Gemini API Key:
```env
GEMINI_API_KEY="your_google_api_key_here"
```

### 3. Running the Pipeline
You can run the entire pipeline through the intuitive Streamlit Web App interface:
```bash
python -m streamlit run app.py
```
Upload any `.html` or `.txt` 10-K filing to the dashboard, and the pipeline will automatically process it, stream real-time logs to the UI, and provide a downloadable CSV of the final dataset.

---

## Architecture, Design Choices & Limitations

The pipeline is split into four distinct, decoupled steps to ensure modularity and ease of debugging.

### Step 1: Parsing & Chunking (`chunker.py`)
- **Approach**: Uses `BeautifulSoup` to parse raw HTML. To preserve semantic meaning, it groups paragraphs (`<p>`) under their respective headers (`<h2>`, `<h3>`, `<b>`) rather than blindly chunking by character count.
- **Design Choices**: 
  - Implemented dynamic chunk sizing (aiming for 200-800 words). If a section is too small, it absorbs the next paragraph. If it's too large, it cleanly splits on sentence boundaries.
- **Evaluation Framework**: Implements a dedicated `ChunkEvaluator` class that calculates structural metrics (e.g., word count distribution, heading density) and saves an `eval.json` report to monitor chunking efficiency.
- **Limitations**: SEC filings use notoriously inconsistent HTML. Deeply nested financial tables often lose their visual columnar structure when flattened to text, making numeric reasoning on complex tables difficult for the LLM downstream.

### Step 2: QA Generation (`qa_generator.py`)
- **Approach**: Utilizes `gemini-2.5-flash` to generate at least one QA pair per chunk. The prompt enforces outputting JSON containing the question, answer, question type (fact, numeric, comparison, multi-step), and difficulty.
- **Design Choices**: 
  - **Batching**: To bypass the severe API rate limits of Google's Free Tier (20 requests/day), chunks are grouped into batches of 15 per API request. 
  - Dynamic limits dynamically request more questions for exceptionally dense chunks.
- **Evaluation Framework**: Enforces quality inline via the LLM prompt. The LLM acts as an expert financial analyst to evaluate and categorize each question by type (fact, numeric, comparison, multi-step) and difficulty (easy, medium, hard).
- **Limitations**: Prompt injection or context drift can occasionally cause the LLM to hallucinate external knowledge not explicitly present in the chunk.

### Step 3: Verification (`verifier.py`)
- **Approach**: Employs an independent "judge" model (`gemini-3.5-flash` at `temperature=0.0`) to read the generated QA pair against the original source passage.
- **Design Choices**:
  - The judge is instructed to return a boolean `supported` flag, a `confidence` score (0-100), and to extract the exact `evidence` quote from the text.
  - Pairs are outright rejected if `supported == False` or `confidence < 90`.
- **Evaluation Framework**: 
  - **LLM-as-a-Judge**: Employs the judge model to independently score answers, returning a boolean `supported` flag and a `confidence` score (0-100).
  - **Sentence Transformers Fallback**: Uses a local `all-MiniLM-L6-v2` model to calculate Cosine Similarity between the generated answer and the quoted evidence. If similarity `< 0.35`, the pair is dropped to prevent fabricated "evidence".
- **Limitations**: The local Sentence Transformer model is small (~80MB). While incredibly fast, it may occasionally struggle with complex logical entailments that require deeper semantic understanding.

### Step 4: Final Output & Deduplication (`export_to_csv.py`)
- **Approach**: Flattens the nested JSON objects and maps the verified evidence string into the final output format.
- **Design Choices**: 
  - **In-Memory Cache**: Maintains an in-memory cache of embedded questions to perform fast local comparisons.
- **Evaluation Framework**: 
  - **Semantic Deduplication**: Uses `sentence-transformers` to evaluate question uniqueness. Every new question is embedded and compared against the cache. If the cosine similarity is `> 0.85` (e.g., "What is the revenue?" vs "State total revenue"), it is evaluated as a duplicate and dropped.
- **Limitations**: The deduplication relies on an $O(N^2)$ in-memory loop. This is perfectly fine for 150 pairs but will degrade exponentially for massive datasets.

---

## Scaling Strategy

If tasked with scaling this pipeline to process **1,000+ QA pairs across multiple documents**, the following architectural upgrades would be required:

1. **Retire API Quotas for Local Inference**:
   Relying on rate-limited public APIs (like the 20 request/day Free Tier) is the biggest bottleneck. I would deploy open-weight models (like `Llama-3-8B-Instruct` or `Mistral-7B`) on a GPU cluster using `vLLM` to achieve massive, rate-limit-free throughput for both generation and verification.
2. **Distributed Message Queues**:
   Transition away from sequential Python loops. Use `Celery` or `RabbitMQ` to distribute chunking, generation, and verification tasks across multiple worker nodes in parallel.
3. **Vector Database for Deduplication**:
   Replace the in-memory array deduplication loop in `export_to_csv.py` with a fast Vector Database (e.g., `Pinecone`, `Milvus`, or `FAISS`). This changes the deduplication complexity from $O(N^2)$ to $O(1)$, allowing for instant semantic duplicate checking against millions of existing questions.
4. **Cloud Storage & State Management**:
   Instead of writing intermediate `chunks.json` files to temporary local folders, raw files would be stored in AWS S3 buckets, and intermediate pipeline state metadata would be tracked in a robust PostgreSQL database.
