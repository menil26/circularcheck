import json
import time
from rag import answer_question, NOT_FOUND_REPLY


def ask_with_retry(question: str):
    for attempt in range(3):
        try:
            return answer_question(question, return_debug=True)
        except Exception as e:
            if "429" in str(e) and attempt < 2:
                print("  [Rate limit reached, waiting 15s before retrying...]")
                time.sleep(15)
            else:
                raise


def run_evaluation(test_file: str = "test_questions.json") -> None:
    with open(test_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    answerable_items = [q for q in dataset if q.get("answerable", True)]
    unanswerable_items = [q for q in dataset if not q.get("answerable", True)]

    correct_answers = 0
    correct_citations = 0
    correct_refusals = 0

    print(f"Running evaluation on {len(dataset)} questions (~2 mins)...\n")

    for idx, item in enumerate(answerable_items, start=1):
        q = item["question"]
        reply, _, score = ask_with_retry(q)
        reply_lower = reply.lower()

        keywords = [kw.lower() for kw in item.get("expected_keywords", [])]
        ans_ok = all(kw in reply_lower for kw in keywords) and (NOT_FOUND_REPLY.lower() not in reply_lower)

        expected_file = (item.get("expected_file") or "").lower()
        expected_page = str(item.get("expected_page") or "")
        cite_ok = (expected_file in reply_lower) and (f"page {expected_page}" in reply_lower)

        if ans_ok:
            correct_answers += 1
        if cite_ok:
            correct_citations += 1

        print(f"[Answerable {idx}] Score={score:.3f} | Ans={ans_ok} | Cite={cite_ok}")
        print(f"  Q: {q}")
        print(f"  A: {reply}\n")
        time.sleep(4.5)

    for idx, item in enumerate(unanswerable_items, start=1):
        q = item["question"]
        reply, _, score = ask_with_retry(q)
        refusal_ok = NOT_FOUND_REPLY.lower() in reply.lower()

        if refusal_ok:
            correct_refusals += 1

        print(f"[Unanswerable {idx}] Score={score:.3f} | Refused={refusal_ok}")
        print(f"  Q: {q}")
        print(f"  A: {reply}\n")
        time.sleep(1.5)

    acc_pct = (correct_answers / len(answerable_items) * 100) if answerable_items else 0.0
    cite_pct = (correct_citations / len(answerable_items) * 100) if answerable_items else 0.0
    refusal_pct = (correct_refusals / len(unanswerable_items) * 100) if unanswerable_items else 0.0

    print("=" * 60)
    print(
        f"Results: accuracy {acc_pct:.1f}%, "
        f"correct citations {cite_pct:.1f}%, "
        f"correct refusals {refusal_pct:.1f}%."
    )
    print("=" * 60)


if __name__ == "__main__":
    run_evaluation()