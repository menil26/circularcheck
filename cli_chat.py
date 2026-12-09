from ingest import ingest_circulars
from rag import answer_question

if __name__ == "__main__":
    ingest_circulars()
    print("\nCircularCheck Terminal Ready (type 'exit' to quit)\n")

    while True:
        q = input("Student: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        answer, chunks, best_score = answer_question(q, return_debug=True)
        print(f"\n[Top Similarity Score: {best_score:.3f}]")
        print(f"Bot: {answer}\n")