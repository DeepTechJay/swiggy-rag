"""
cli.py — Command-Line Interface for Swiggy Annual Report RAG
Run: python cli.py
"""
import sys
import logging

sys.path.insert(0, "src")

from colorama import Fore, Style, init as colorama_init

from embeddings import get_embedding_model
from vector_store import load_vector_store, get_retriever
from llm import get_llm
from rag_chain import query_rag
from config import TOP_K_RETRIEVAL

colorama_init(autoreset=True)
logging.basicConfig(level=logging.WARNING)  # Quiet in CLI mode

BANNER = f"""
{Fore.YELLOW}{'='*65}
  🍊  Swiggy Annual Report FY 2023-24 — AI Q&A System (RAG)
{'='*65}{Style.RESET_ALL}
Type your question and press Enter.
Commands: {Fore.CYAN}exit{Style.RESET_ALL} / {Fore.CYAN}quit{Style.RESET_ALL} → exit  |  {Fore.CYAN}clear{Style.RESET_ALL} → new session
"""

SAMPLE_QS = [
    "What was Swiggy's total revenue in FY 2023-24?",
    "Who is the MD and CEO of Swiggy?",
    "What is Swiggy's net loss for the year?",
    "What are the key business segments of Swiggy?",
]


def print_result(result: dict, show_context: bool = True):
    print(f"\n{Fore.GREEN}{'─'*65}")
    print(f"  ANSWER{Style.RESET_ALL}")
    print(f"{Fore.GREEN}{'─'*65}{Style.RESET_ALL}")
    print(result["answer"])

    if show_context and result["source_documents"]:
        print(f"\n{Fore.CYAN}{'─'*65}")
        print("  SUPPORTING CONTEXT")
        print(f"{'─'*65}{Style.RESET_ALL}")
        for i, doc in enumerate(result["source_documents"], 1):
            page = doc.metadata.get("page_number", "?")
            src  = doc.metadata.get("source", "")
            snippet = doc.page_content[:300].replace("\n", " ")
            print(f"\n{Fore.YELLOW}[Passage {i}] {src} — Page {page}{Style.RESET_ALL}")
            print(f"  {snippet}…")

    print()


def main():
    print(BANNER)

    print(f"{Fore.CYAN}Loading RAG components …{Style.RESET_ALL}")
    embedding_model = get_embedding_model()
    vector_store    = load_vector_store(embedding_model)
    retriever       = get_retriever(vector_store, top_k=TOP_K_RETRIEVAL)
    llm             = get_llm(temperature=0.0)
    print(f"{Fore.GREEN}✅  System ready!{Style.RESET_ALL}\n")

    print(f"{Fore.YELLOW}Sample questions you can ask:{Style.RESET_ALL}")
    for i, q in enumerate(SAMPLE_QS, 1):
        print(f"  {i}. {q}")
    print()

    show_ctx = True

    while True:
        try:
            user_input = input(f"{Fore.YELLOW}You >{Style.RESET_ALL} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{Fore.CYAN}Goodbye!{Style.RESET_ALL}")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print(f"{Fore.CYAN}Goodbye!{Style.RESET_ALL}")
            break
        if user_input.lower() == "clear":
            print("\033[2J\033[H")
            print(BANNER)
            continue
        if user_input.lower() == "toggle context":
            show_ctx = not show_ctx
            print(f"Context display: {'ON' if show_ctx else 'OFF'}")
            continue

        print(f"{Fore.CYAN}Searching …{Style.RESET_ALL}")
        result = query_rag(user_input, retriever, llm)
        print_result(result, show_context=show_ctx)


if __name__ == "__main__":
    main()
