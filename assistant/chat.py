"""Chat with your documents in the terminal (the same agent and databases as the web page).

    python chat.py               documents/ is indexed first (new or changed files only), then the chat starts
    python chat.py rebuild       empty both databases and index everything in documents/ again

Run either this or app.py, not both: Chroma's files are not meant to be written by two processes at once.
Commands in the chat: exit | new | sources
"""
import sys
import uuid

import agent
import documents
import store


def main() -> None:
    documents.index_folder(rebuild="rebuild" in sys.argv)
    thread_id = str(uuid.uuid4())
    print("\nLocal document chat. Commands: exit | new | sources")
    print("Scanned PDFs and images in documents/ are read with the OCR.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
        if not text:
            continue
        if text.lower() == "exit":
            break
        if text.lower() == "new":
            thread_id = str(uuid.uuid4())
            print("New conversation started.\n")
            continue
        if text.lower() == "sources":
            for d in store.list_documents(documents.db):
                print(f"  [{d['status']}] {d['filename']}: {d['pages']} page(s), {d['ocr_pages']} by OCR, {d['chunks']} chunk(s)")
            print("Documents folder:", documents.DOCUMENTS_DIR)
            print("Databases:", store.DB_PATH, "and", documents.CHROMA_DIR, "\n")
            continue
        try:
            print("\nAI:", agent.ask(text, thread_id)["answer"], "\n")
        except Exception as e:  # e.g. Ollama not running: say so and keep the chat open
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
