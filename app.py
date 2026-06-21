import streamlit as st
import uuid
import os
import sys
import shutil
import subprocess
import time
from pathlib import Path

st.set_page_config(page_title="Caliper QA Generator", layout="wide")
st.title("SEC 10-K QA Dataset Generator")
st.markdown("Upload a 10-K filing to automatically parse, generate, verify, and deduplicate a high-quality QA dataset.")

uploaded_file = st.file_uploader("Upload SEC 10-K HTML Filing", type=["html", "txt"])

def run_step(command, title, container):
    """Runs a subprocess and streams logs to the provided Streamlit container."""
    with container.container():
        st.subheader(title)
        with st.spinner("Processing..."):
            log_placeholder = st.empty()
            
            # Start the subprocess
            process = subprocess.Popen(
                command, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.STDOUT, 
                text=True,
                bufsize=1
            )
            
            logs = []
            # Read stdout line by line as it is printed
            for line in iter(process.stdout.readline, ""):
                logs.append(line)
                # Display only the last 30 lines to keep the UI clean
                display_logs = "".join(logs[-30:])
                log_placeholder.code(display_logs, language="bash")
                
            process.wait()
            
            if process.returncode != 0:
                st.error(f"{title} Failed! Please check the logs above.")
                return False
                
            st.success(f"{title} Completed Successfully!")
            time.sleep(2)  # Pause to let the user register the success before it gets wiped
            return True

if uploaded_file is not None:
    if st.button("Start Pipeline"):
        
        # 1. Scalable Concurrency: Create Unique Session Directory
        session_id = str(uuid.uuid4())
        session_dir = Path("sessions") / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        
        # Session File Paths
        input_html = session_dir / "input.html"
        chunks_json = session_dir / "chunks.json"
        qa_dataset_json = session_dir / "qa_dataset.json"
        qa_verified_json = session_dir / "qa_verified_dataset.json"
        final_csv = session_dir / "final_qa_dataset.csv"
        eval_json = session_dir / "eval.json"
        
        # Save the uploaded file to disk so subprocesses can read it
        with open(input_html, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        st.success(f"File uploaded successfully! Initializing Pipeline...")
        
        # Use the exact same python executable that is running Streamlit (.venv)
        python_exe = sys.executable  
        
        # Master container for live pipeline views
        step_container = st.empty()
        
        # ────────────────────────────────────────────────────────────
        # STEP 1: Parse and Chunk
        # ────────────────────────────────────────────────────────────
        cmd1 = [python_exe, "chunker.py", "--input", str(input_html), "--output", str(chunks_json), "--eval", "--eval-output", str(eval_json)]
        if not run_step(cmd1, "Step 1: Parsing & Chunking", step_container):
            st.stop()
            
        step_container.empty() # Wipes the UI for Step 1
        
        # ────────────────────────────────────────────────────────────
        # STEP 2: QA Generation
        # ────────────────────────────────────────────────────────────
        cmd2 = [python_exe, "qa_generator.py", "--input", str(chunks_json), "--output", str(qa_dataset_json)]
        if not run_step(cmd2, "Step 2: Generating QA Pairs (Gemini)", step_container):
            st.stop()
            
        step_container.empty() # Wipes the UI for Step 2
        
        # ────────────────────────────────────────────────────────────
        # STEP 3: Verification & Deduplication
        # ────────────────────────────────────────────────────────────
        cmd3 = [python_exe, "verifier.py", "--input", str(qa_dataset_json), "--output", str(qa_verified_json)]
        if not run_step(cmd3, "Step 3: Verifying Ground Truth Evidence", step_container):
            st.stop()
            
        step_container.empty() # Wipes the UI for Step 3
        
        # ────────────────────────────────────────────────────────────
        # STEP 4: Output to CSV
        # ────────────────────────────────────────────────────────────
        cmd4 = [python_exe, "export_to_csv.py", "--input", str(qa_verified_json), "--output", str(final_csv)]
        if not run_step(cmd4, "Step 4: Formatting Dataset & Final Deduplication", step_container):
            st.stop()
            
        step_container.empty() # Wipes the UI for Step 4
        
        # ────────────────────────────────────────────────────────────
        # CLEANUP & DOWNLOAD
        # ────────────────────────────────────────────────────────────
        # Load final CSV into memory to serve via download button
        if final_csv.exists():
            with open(final_csv, "rb") as f:
                csv_data = f.read()
                
            st.success("Pipeline finished completely! Generating your CSV...")
            st.balloons()
            
            st.download_button(
                label="📥 Download Final QA Dataset (CSV)",
                data=csv_data,
                file_name="caliper_qa_dataset.csv",
                mime="text/csv",
                type="primary"
            )
        else:
            st.error("Final CSV was not generated. Check terminal logs.")

        # Scalability Cleanup: Delete all intermediate files to save disk space
        try:
            if input_html.exists(): input_html.unlink()
            if chunks_json.exists(): chunks_json.unlink()
            if qa_dataset_json.exists(): qa_dataset_json.unlink()
            if qa_verified_json.exists(): qa_verified_json.unlink()
            if eval_json.exists(): eval_json.unlink()
            if final_csv.exists(): final_csv.unlink()
            if session_dir.exists(): session_dir.rmdir()
            log.info(f"Cleaned up session directory: {session_dir}")
        except Exception as e:
            st.warning(f"Cleanup failed partially: {e}")
