import asyncio
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
from groq import AsyncGroq
from sklearn.metrics import classification_report, confusion_matrix
from pydantic import BaseModel, Field, BeforeValidator
from typing import Annotated, Literal

# Load environment configuration variables securely
load_dotenv()

# =====================================================================
# 1. API SCHEMA DEFINITION & PARSING STRUCTS
# =====================================================================

# Simple preprocess function to force incoming data to lower case before checking types
def normalize_lowercase(v: str) -> str:
    if isinstance(v, str):
        return v.strip().lower()
    return v

class SentimentTarget(BaseModel):
    """Enforces the Groq model to return only valid target classification enums, handling case sensitivity anomalies safely."""
    sentiment: Annotated[
        Literal["positive", "neutral", "negative"], 
        BeforeValidator(normalize_lowercase)
    ] = Field(
        description="The target category label representing the customer's call sentiment."
    )

async def evaluate_single_row(semaphore, client, row_id, snippet, model_name) -> dict:
    """
    Evaluates a single snippet using Groq's JSON mode structured output.
    Leverages non-blocking async contexts with concurrency safeguards.
    """
    async with semaphore:
        try:
            # We use groq's chat completions with a strict JSON schema format layer
            response = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are a strict text classification engine. You must output JSON matching the requested schema layout."
                    },
                    {
                        "role": "user", 
                        "content": f"Classify the sentiment of this text snippet: '{snippet}'"
                    }
                ],
                # Instructs Groq's server-side sampler to enforce our Pydantic schema structure
                response_format={"type": "json_object", "schema": SentimentTarget.model_json_schema()},
                temperature=0.0  # Clear temperature variance for repeatable evaluations
            )
            
            # Parse the incoming JSON string straight into our Pydantic object model format
            raw_content = response.choices[0].message.content
            parsed_payload = SentimentTarget.model_validate_json(raw_content)
            
            return {"id": row_id, "predicted_label": parsed_payload.sentiment, "error": None}
            
        except Exception as e:
            return {"id": row_id, "predicted_label": "failed_api", "error": str(e)}

async def execute_validation_pipeline(df, concurrency_limit, progress_bar, model_name):
    """
    Coordinates asynchronous connection pooling across the dataset rows.
    """
    # Auto-resolves authentication parameters looking directly for GROQ_API_KEY
    client = AsyncGroq()
    semaphore = asyncio.Semaphore(concurrency_limit)
    
    tasks = []
    for _, row in df.iterrows():
        tasks.append(evaluate_single_row(semaphore, client, row['id'], row['snippet'], model_name))
    
    results = []
    for processed_future in asyncio.as_completed(tasks):
        completed_res = await processed_future
        results.append(completed_res)
        progress_bar.progress(len(results) / len(df))

        # 💡 INTENTIONAL PACE BRAKE FOR GROQ FREE TIER (30 RPM Limit)
        # Sleeping briefly ensures our parallel requests don't instantly burst past the limit
        await asyncio.sleep(2.1)
        
    return pd.DataFrame(results)

# =====================================================================
# 2. EXECUTIVE USER INTERFACE (STREAMLIT)
# =====================================================================

st.set_page_config(page_title="Groq Sentiment Harness", layout="wide")

st.title("⚡ Enterprise LLM Evaluation Harness")
st.caption("Alcian Professional Build Task Dashboard — Connected via Groq API Cloud Infrastructure")

# Status check for security variables
api_ready = bool(os.environ.get("GROQ_API_KEY"))

st.sidebar.header("⚙️ Harness Parameters")
if api_ready:
    st.sidebar.success("🔒 Groq API Key Loaded")
else:
    st.sidebar.warning("⚠️ No API Key found in environment variables.")
    manual_key = st.sidebar.text_input("Enter Groq API Key Manually", type="password")
    if manual_key:
        os.environ["GROQ_API_KEY"] = manual_key
        api_ready = True

# Model selection for Groq execution engines
target_model = st.sidebar.selectbox(
    "Target Inference Model",
    ["llama-3.3-70b-versatile",  # Current flagship production model
        "llama-3.1-8b-instant",     # Highly optimized budget speed king
        "openai/gpt-oss-120b"],
    index=0,
    help="Select the Groq hosted LLM engine you wish to benchmark."
)

concurrency = st.sidebar.slider("Async Worker Pool Throttle", 1, 15, 5, 
                                help="Adjusts concurrent requests to remain clear of Groq's RPM/TPM rate limits.")
uploaded_file = st.sidebar.file_uploader("Upload Benchmark Source Dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    try:
        # Load and verify structural properties of raw datasets safely
        df = pd.read_csv(uploaded_file)
        df.columns = df.columns.str.strip()
        df['label'] = df['label'].str.strip().str.lower()
        
        st.subheader("📋 Human-Annotated Dataset Matrix (Ground Truth)")
        st.dataframe(df, use_container_width=True, height=180)
        
        # UI Execution Action Trigger
        if st.button("🚀 Execute Distributed Validation Run"):
            if not api_ready:
                st.error("Execution Prevented: Please establish your GROQ_API_KEY parameter config inside the sidebar.")
                st.stop()
                
            progress_bar = st.progress(0.0)
            with st.spinner(f"Streaming records asynchronously through {target_model}..."):
                results_df = asyncio.run(execute_validation_pipeline(df, concurrency, progress_bar, target_model))
            
            # Post-processing analytics merges
            final_df = pd.merge(df, results_df, on="id")
            final_df['is_correct'] = final_df['label'] == final_df['predicted_label']
            
            # Commit processing dump automatically to project footprint directory
            final_df.to_csv("evaluation_results_output.csv", index=False)
            st.success("✅ Evaluation Pipeline Finished! Persistent state log written to 'evaluation_results_output.csv'")
            
            # Performance Aggregation Metrics Layout
            st.header("📈 Macro Level System Summary")
            m1, m2, m3 = st.columns(3)
            accuracy_score = final_df['is_correct'].mean()
            m1.metric("Overall System Accuracy", f"{accuracy_score:.2%}")
            m2.metric("Aligned Completions", len(final_df[final_df['is_correct'] == True]))
            m3.metric("System Operational Failures", len(final_df[final_df['predicted_label'] == 'failed_api']))
            
            # Segmented Diagnostic Breakdown Section
            st.header("🔍 Granular Failure Telemetry")
            tab1, tab2, tab3 = st.tabs(["❌ Discrepancy Matrix Log", "📊 Statistical Reports", "🎯 Confusion Shifts"])
            
            with tab1:
                st.subheader("Isolated Misclassifications")
                failures = final_df[final_df['is_correct'] == False]
                if not failures.empty:
                    st.write("These samples show where the LLM's classification disagreed with the human ground truth label:")
                    st.dataframe(failures[['id', 'snippet', 'label', 'predicted_label', 'error']], use_container_width=True)
                else:
                    st.success("Outstanding Performance! Zero parsing discrepancies logged during execution.")
                    
            with tab2:
                st.subheader("Classification Precision and F1-Scores")
                valid_set = final_df[final_df['predicted_label'] != 'failed_api']
                try:
                    matrix_report = classification_report(valid_set['label'], valid_set['predicted_label'], output_dict=True)
                    st.json(matrix_report)
                except Exception as ex:
                    st.warning(f"Could not print distribution summaries: {ex}")
                    
            with tab3:
                st.subheader("True vs Predicted Label Inversion")
                try:
                    labels_list = sorted(list(df['label'].unique()))
                    conf_matrix = confusion_matrix(valid_set['label'], valid_set['predicted_label'], labels=labels_list)
                    cm_dataframe = pd.DataFrame(conf_matrix, index=[f"True {lbl}" for lbl in labels_list], columns=[f"Pred {lbl}" for lbl in labels_list])
                    st.table(cm_dataframe)
                except Exception as ex:
                    st.error(f"Failed to compile alignment tables: {ex}")
                    
            st.header("📂 Complete Evaluation Export Log View")
            st.dataframe(final_df, use_container_width=True)
            
    except Exception as runtime_err:
        st.error(f"Pipeline Interruption Error: {runtime_err}")
else:
    st.info("👈 Connect your file infrastructure! Drop your `sentiment_eval_dataset (1).csv` target inside the sidebar queue to begin.")