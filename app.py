"""
app.py — Gradio Web Interface for Swiggy Annual Report RAG
Run: python app.py
"""
import sys
import logging

sys.path.insert(0, "src")

import gradio as gr

from embeddings import get_embedding_model
from vector_store import load_vector_store, get_retriever
from llm import get_llm
from rag_chain import query_rag
from config import TOP_K_RETRIEVAL

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Load components once at startup ──────────────────────────────────────────
logger.info("Initialising RAG components …")
embedding_model = get_embedding_model()
vector_store    = load_vector_store(embedding_model)
retriever       = get_retriever(vector_store, top_k=TOP_K_RETRIEVAL)
llm             = get_llm(temperature=0.0)
logger.info("✅  RAG system ready.")

# ── Sample questions ──────────────────────────────────────────────────────────
SAMPLE_QUESTIONS = [
    "What was Swiggy's total revenue in FY 2023-24?",
    "Who are the board of directors of Swiggy?",
    "What is Swiggy's net loss for FY 2023-24?",
    "What is Swiggy Instamart?",
    "What are the key risks mentioned in the annual report?",
    "What is Swiggy's CSR spending?",
    "Who is the MD and CEO of Swiggy?",
    "What is Swiggy's employee count?",
    "What dividend was declared by Swiggy?",
    "What is the auditor's opinion on Swiggy's financial statements?",
]


# ── Core answer function ──────────────────────────────────────────────────────

def answer_question(question: str, show_context: bool) -> tuple[str, str]:
    """Called by Gradio on submit."""
    if not question.strip():
        return "⚠️ Please enter a question.", ""

    result = query_rag(question.strip(), retriever, llm)
    answer = result["answer"]

    context_md = ""
    if show_context and result["source_documents"]:
        parts = []
        for i, doc in enumerate(result["source_documents"], 1):
            page = doc.metadata.get("page_number", "?")
            src  = doc.metadata.get("source", "")
            snippet = doc.page_content[:400].replace("\n", " ")
            parts.append(
                f"**📄 Passage {i}** — *{src}*, Page {page}\n\n> {snippet}…"
            )
        context_md = "\n\n---\n\n".join(parts)

    return answer, context_md


# ── Gradio UI ─────────────────────────────────────────────────────────────────

TITLE = "🍊 Swiggy Annual Report — AI Q&A (RAG)"
DESCRIPTION = """
Ask any question about **Swiggy's Annual Report FY 2023-24**.  
The system retrieves relevant passages from the document and generates a grounded answer.  
It will **not hallucinate** — if the answer is not in the report, it will say so.
"""

with gr.Blocks(
    title=TITLE,
    theme=gr.themes.Soft(primary_hue="orange"),
    css="""
    #header { text-align: center; padding: 10px 0; }
    #answer-box textarea { font-size: 15px; }
    """,
) as demo:

    gr.Markdown(f"# {TITLE}", elem_id="header")
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column(scale=2):
            question_box = gr.Textbox(
                label="Your Question",
                placeholder="e.g. What was Swiggy's net revenue in FY 2023-24?",
                lines=3,
            )
            with gr.Row():
                submit_btn = gr.Button("🔍 Ask", variant="primary")
                clear_btn  = gr.Button("🗑️ Clear")

            show_context_chk = gr.Checkbox(
                label="Show supporting context passages",
                value=True,
            )

            gr.Markdown("**💡 Sample Questions:**")
            for q in SAMPLE_QUESTIONS:
                gr.Button(q, size="sm").click(
                    fn=lambda x=q: x,
                    outputs=question_box,
                )

        with gr.Column(scale=3):
            answer_box = gr.Textbox(
                label="Answer",
                lines=8,
                interactive=False,
                elem_id="answer-box",
            )
            context_box = gr.Markdown(label="Supporting Context")

    # Events
    submit_btn.click(
        fn=answer_question,
        inputs=[question_box, show_context_chk],
        outputs=[answer_box, context_box],
    )
    question_box.submit(
        fn=answer_question,
        inputs=[question_box, show_context_chk],
        outputs=[answer_box, context_box],
    )
    clear_btn.click(
        fn=lambda: ("", "", ""),
        outputs=[question_box, answer_box, context_box],
    )

    gr.Markdown(
        "---\n*Built with LangChain · FAISS · Sentence-Transformers · Gradio*  \n"
        "Source: [Swiggy Annual Report FY 2023-24]"
        "(https://www.swiggy.com/investor-relations)"
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
