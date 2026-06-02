Markdown
# LLM Sentiment Classifier Evaluation Harness

An asynchronous evaluation framework designed to run tests against local LLM instances (`gemma:2b`) via Ollama. Built explicitly for the Alcian Junior AI Engineer Technical Assessment.

## 🚀 Setup & Execution Instructions

1. **Verify Ollama is Running Locally:**
   Make sure your local instance is active and has the target model pulled:
   ```bash
   ollama run gemma:2b
Install Dependencies:
Install required Python libraries inside a virtual environment:

Bash
pip install -r requirements.txt
Launch the User Interface:
Run the dashboard app using Streamlit:

Bash
streamlit run app.py
Run Evaluation:
Open the displayed URL in your browser, upload the dataset CSV via the sidebar, adjust your parallel processing speed, and trigger the evaluation run.

🧠 Architectural Design Choices & Prompts Addressed
1. Robust Output Constraints (Edge Cases)
Problem: LLMs often output conversation noise like "The sentiment is positive!" or markdown wrapping.

Solution: A clean_llm_response() post-processing function parses the raw string to extract exact matches (positive, neutral, negative). If an API connection entirely breaks, it cleanly drops a failed_api identifier into the cell rather than crashing the loop.

2. Execution Trade-offs: Serial vs Parallel Scaling
Running 100 rows sequentially takes too much time.

Running all 100 rows simultaneously via async loops would cause high-CPU stress or context canvas thrashing on a local computer.

Solution: Implemented an asynchronous architecture utilizing an async Semaphore Lock throttled to a default value of 4 workers. This optimizes throughput speed while ensuring the local system remains highly responsive.

3. Data Insights & Failure Nuances Found
Upon reviewing the 100-row file before engineering, a couple of unique situations were found:

Label Anomaly: Row ID 15 ("I love that idea, let's do it.") is explicitly labeled as negative in the ground-truth set. This looks like a file error or extreme sarcasm. The harness will deliberately call out the model's divergence here.

Imbalance Matrix: The distribution is highly skewed toward Positive samples. The engine uses Scikit-Learn metrics to generate custom F1 and Recall structures, showing where the model fails across minor classes rather than relying solely on arbitrary overall accuracy metrics.

4. Enterprise Scaling Strategies (10,000+ rows)
If we were to scale this harness up to large datasets:

Compute layer: Pandas would be swapped for Polars or Apache Spark to run distributed processing out of RAM limits.

Inference Optimization: Instead of individual HTTP post-calls, we would migrate to the provider's batch processing endpoints (vLLM or bulk batch processing lines) to save processing costs and prevent hitting rate limitations.