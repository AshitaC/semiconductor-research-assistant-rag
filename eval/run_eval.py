"""
run_eval.py - evaluate the Semiconductor Research Assistant against the golden dataset.

Runs the app's own pipeline (rag.process_inputs + rag.generate_answer) over every question in
golden_dataset.jsonl and scores:

  1. Context recall     (no LLM)  share of evidence quotes / source pages that were retrieved
  2. Context precision  (no LLM)  rank-weighted share of retrieved chunks that are relevant
  3. Faithfulness       (LLM judge) supported claims / all claims in the answer
  4. Answer relevancy   (LLM + embeddings) similarity between the question and questions
                                  the judge generates from the answer
  + Answer correctness  (no LLM)  key facts found in the answer
  + Refusal on traps    (LLM judge) did it decline the 6 unanswerable questions?

Usage (from the project folder, in the same environment the app runs in):
    python eval/run_eval.py --pdf-dir "<folder with the 11 papers>"
Options:
    --k 5                  chunks retrieved per question (app default 5)
    --judge-model ...      Groq model for judging (default openai/gpt-oss-120b; env JUDGE_MODEL)
    --only q01,q02,u01     run a subset
    --fresh                ignore cached results and start over
    --sleep 2              seconds between LLM calls (free-tier rate limits)
    --no-judge             skip faithfulness, relevancy and refusal (no extra LLM calls)

Results go to eval/results/: per_question.csv, summary.json, raw.jsonl (cache; reruns resume).
Needs GROQ_API_KEY in the environment or in the project's .env, like the app.
"""
import argparse, csv, io, json, os, re, sys, time, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent

# ---------------------------------------------------------------- text matching
def squash(s: str) -> str:
    """Lowercase, NFKC, remove spaces, hyphens and commas, map '×' to 'x'.
    Robust to PDF line breaks, '1.2 TB/s' vs '1.2TB/s', non-breaking hyphens ('MR‑MUF'), '1,600' vs '1600', '3×' vs '3X'."""
    s = unicodedata.normalize("NFKC", s or "").lower().replace("×", "x")
    return re.sub(r"[\s\-­‐-―,]", "", s)

def parse_sources(s):
    out = []
    for item in filter(None, (s or "").split(";")):
        fn, p = item.rsplit("#p", 1)
        out.append((fn, int(p)))
    return out

# ---------------------------------------------------------------- retrieval metrics (no LLM)
def chunk_relevance(chunks, quotes, pages, mode):
    """1/0 per retrieved chunk. strict: contains an evidence quote. lenient: from a cited page."""
    qs = [squash(q) for q in quotes]
    rel = []
    for c in chunks:
        if mode == "strict":
            t = squash(c["text"]); rel.append(int(any(q in t for q in qs)))
        else:
            rel.append(int((c["source"], c["page"]) in pages))
    return rel

def context_recall(chunks, quotes, pages, mode):
    if mode == "strict":
        if not quotes: return None
        alltext = squash(" ".join(c["text"] for c in chunks))
        return sum(squash(q) in alltext for q in quotes) / len(quotes)
    if not pages: return None
    got = {(c["source"], c["page"]) for c in chunks}
    return sum(p in got for p in pages) / len(pages)

def context_precision(rel):
    """Average precision over ranks holding a relevant chunk (RAGAS-style). 0 if none relevant."""
    if not rel: return None
    hits, total = 0, 0.0
    for i, r in enumerate(rel, 1):
        if r:
            hits += 1; total += hits / i
    return total / hits if hits else 0.0

def answer_correct(answer, key_facts, min_keys):
    keys = [k for k in (key_facts or "").split("|") if k]
    if not keys: return None
    a = squash(answer)
    return int(sum(squash(k) in a for k in keys) >= int(min_keys))

# ---------------------------------------------------------------- LLM helpers
def extract_json(text):
    if not text: return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except json.JSONDecodeError: return None

def with_retry(fn, sleep, tries=5):
    """Call fn() after `sleep` seconds, retrying with backoff on errors (rate limits, timeouts)."""
    for attempt in range(tries):
        try:
            time.sleep(sleep)
            return fn()
        except Exception as e:
            wait = min(60, 5 * 2 ** attempt)
            print(f"   LLM call failed ({type(e).__name__}: {str(e)[:80]}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("LLM call failed after retries")

def call_llm(llm, prompt, sleep, tries=5):
    out = with_retry(lambda: llm.invoke(prompt), sleep, tries)
    return getattr(out, "content", str(out))

FAITH_PROMPT = """You are grading a RAG system. Use ONLY the context to judge.

Step 1: Decide if the ANSWER is a refusal, meaning it says the context does not contain the information needed (it may add related facts, but its main message is that it cannot answer).
Step 2: List every factual claim in the ANSWER (skip statements about the context being insufficient). For each claim decide if the CONTEXT supports it.

Return JSON only:
{{"is_refusal": true/false, "claims": [{{"claim": "...", "supported": true/false}}]}}

CONTEXT:
{context}

ANSWER:
{answer}
"""

RELEVANCY_PROMPT = """Read the answer below and write 3 different questions that this answer would be a direct, complete response to.
Return JSON only: {{"questions": ["...", "...", "..."]}}

ANSWER:
{answer}
"""

def judge_faithfulness(judge, answer, chunks, sleep):
    context = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1))
    data = extract_json(call_llm(judge, FAITH_PROMPT.format(context=context, answer=answer), sleep)) or {}
    claims = data.get("claims") or []
    supported = sum(bool(c.get("supported")) for c in claims)
    return bool(data.get("is_refusal")), claims, (supported / len(claims) if claims else None)

def judge_relevancy(judge, emb, question, answer, sleep):
    data = extract_json(call_llm(judge, RELEVANCY_PROMPT.format(answer=answer), sleep)) or {}
    gen = [q for q in (data.get("questions") or []) if isinstance(q, str) and q.strip()][:3]
    if not gen: return None, []
    import numpy as np
    v = np.array(emb.embed_documents([question] + gen), dtype=float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return float((v[1:] @ v[0]).mean()), gen

# ---------------------------------------------------------------- app pipeline
class UploadedPDF:
    """Mimics a Streamlit UploadedFile: .name and .read(), which is all rag.process_inputs uses."""
    def __init__(self, path):
        self.name = Path(path).name; self._b = Path(path).read_bytes()
    def read(self): return self._b

def build_index(rag, pdf_dir):
    state = {}
    pdfs = sorted(Path(pdf_dir).glob("*.pdf"))
    if not pdfs: sys.exit(f"No PDFs found in {pdf_dir}")
    print(f"Indexing {len(pdfs)} PDFs with the app's process_inputs ...")
    for msg in rag.process_inputs([], [UploadedPDF(p) for p in pdfs], state):
        if msg.startswith(("[ERROR]", "[SUCCESS] Successfully indexed")): print("  ", msg)
    return state

def retrieve(state, question, k):
    retriever = state["vector_store"].as_retriever(search_type="similarity", search_kwargs={"k": k})
    return [{"text": d.page_content, "source": d.metadata.get("source"), "page": d.metadata.get("page")}
            for d in retriever.invoke(question)]

def get_embeddings(state):
    vs = state["vector_store"]
    return getattr(vs, "embeddings", None) or getattr(vs, "_embedding_function")

# ---------------------------------------------------------------- main
def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None

def summarize(rows):
    ans = [r for r in rows if r["answerable"]]; un = [r for r in rows if not r["answerable"]]
    s = {
        "n_questions": len(rows), "n_answerable": len(ans), "n_unanswerable": len(un),
        "context_recall_strict": mean(r["context_recall_strict"] for r in ans),
        "context_recall_page": mean(r["context_recall_page"] for r in ans),
        "context_precision_strict": mean(r["context_precision_strict"] for r in ans),
        "context_precision_page": mean(r["context_precision_page"] for r in ans),
        "faithfulness": mean(r["faithfulness"] for r in rows),
        "answer_relevancy": mean(r["answer_relevancy"] for r in rows),
        "answer_correctness": mean(r["answer_correct"] for r in ans),
        "refused_when_should (unanswerable)": mean(None if r["is_refusal"] is None else int(r["is_refusal"]) for r in un),
        "refused_when_shouldnt (answerable)": mean(None if r["is_refusal"] is None else int(r["is_refusal"]) for r in ans),
    }
    by_type = {}
    for t in sorted({r["question_type"] for r in ans}):
        g = [r for r in ans if r["question_type"] == t]
        by_type[t] = {"n": len(g), "recall_strict": mean(r["context_recall_strict"] for r in g),
                      "precision_strict": mean(r["context_precision_strict"] for r in g),
                      "faithfulness": mean(r["faithfulness"] for r in g),
                      "relevancy": mean(r["answer_relevancy"] for r in g),
                      "correct": mean(r["answer_correct"] for r in g)}
    s["by_question_type"] = by_type
    return s

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--golden", default=str(HERE / "golden_dataset.jsonl"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b"))
    ap.add_argument("--only", default="")
    ap.add_argument("--sleep", type=float, default=2.0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(PROJECT))
    os.chdir(PROJECT)  # so rag's load_dotenv() finds the project's .env
    import rag

    golden = [json.loads(l) for l in open(args.golden, encoding="utf-8") if l.strip()]
    if args.only:
        keep = set(args.only.split(",")); golden = [g for g in golden if g["qid"] in keep]

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "raw.jsonl"
    if args.fresh and raw_path.exists(): raw_path.unlink()
    done = {}
    if raw_path.exists():
        for l in open(raw_path, encoding="utf-8"):
            r = json.loads(l); done[r["qid"]] = r
    # Rescore answer correctness on cached rows so matcher changes apply without rerunning the LLM.
    # (Strict recall/precision can't be rescored: the cache doesn't keep chunk text.)
    by_qid = {g["qid"]: g for g in golden}
    for qid, r in done.items():
        g = by_qid.get(qid)
        if g and g["answerable"]:
            r["answer_correct"] = answer_correct(r["answer"], g["key_facts"], g["min_key_facts"])
    todo = [g for g in golden if g["qid"] not in done]
    print(f"{len(golden)} questions, {len(done)} cached, {len(todo)} to run. k={args.k}")

    judge = emb = None
    if todo:
        state = build_index(rag, args.pdf_dir)
        app_model = getattr(state["llm"], "model_name", None) or getattr(state["llm"], "model", "?")
        if not args.no_judge:
            from langchain_groq import ChatGroq
            judge = ChatGroq(model=args.judge_model, temperature=0, max_tokens=4000)  # reasoning models spend tokens before the JSON
            emb = get_embeddings(state)
            if args.judge_model == app_model:
                print("Note: the judge is the same model as the app, which can flatter the scores.")
        print(f"App model: {app_model} | Judge: {'none' if args.no_judge else args.judge_model}")

    for i, g in enumerate(todo, 1):
        qid, q = g["qid"], g["question"]
        print(f"[{i}/{len(todo)}] {qid}: {q[:70]}")
        answer, _ = with_retry(lambda: rag.generate_answer(q, state, k=args.k), args.sleep)
        chunks = retrieve(state, q, args.k)
        quotes = [x for x in g["evidence_quotes"].split(" || ") if x]
        pages = parse_sources(g["relevant_sources"])
        rel_s = chunk_relevance(chunks, quotes, pages, "strict")
        rel_p = chunk_relevance(chunks, quotes, pages, "page")
        r = {"qid": qid, "question": q, "question_type": g["question_type"], "difficulty": g["difficulty"],
             "answerable": g["answerable"], "answer": answer,
             "retrieved": [f"{c['source']}#p{c['page']}" for c in chunks],
             "relevant_strict": rel_s, "relevant_page": rel_p,
             "context_recall_strict": context_recall(chunks, quotes, pages, "strict") if g["answerable"] else None,
             "context_recall_page": context_recall(chunks, quotes, pages, "page") if g["answerable"] else None,
             "context_precision_strict": context_precision(rel_s) if g["answerable"] else None,
             "context_precision_page": context_precision(rel_p) if g["answerable"] else None,
             "answer_correct": answer_correct(answer, g["key_facts"], g["min_key_facts"]) if g["answerable"] else None,
             "is_refusal": None, "faithfulness": None, "answer_relevancy": None, "claims": [], "generated_questions": []}
        if judge is not None:
            refusal, claims, faith = judge_faithfulness(judge, answer, chunks, args.sleep)
            r.update(is_refusal=refusal, claims=claims)
            if refusal:
                # Traps: declining is the right, faithful, relevant behaviour.
                # Answerable: a refusal makes no claims (faithfulness n/a) and doesn't answer (relevancy 0).
                r["faithfulness"] = 1.0 if not g["answerable"] else None
                r["answer_relevancy"] = 1.0 if not g["answerable"] else 0.0
            else:
                r["faithfulness"] = faith
                r["answer_relevancy"], r["generated_questions"] = judge_relevancy(judge, emb, q, answer, args.sleep)
        with open(raw_path, "a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done[qid] = r

    rows = [done[g["qid"]] for g in golden if g["qid"] in done]
    cols = ["qid", "question_type", "difficulty", "answerable", "context_recall_strict", "context_recall_page",
            "context_precision_strict", "context_precision_page", "faithfulness", "answer_relevancy",
            "answer_correct", "is_refusal", "retrieved", "question", "answer"]
    with open(out / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({**r, "retrieved": "; ".join(r["retrieved"])})
    summary = summarize(rows)
    summary.update(k=args.k, judge_model=None if args.no_judge else args.judge_model)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ SCORECARD ================")
    for key, val in summary.items():
        if key != "by_question_type": print(f"{key:40s} {val}")
    print("\nBy question type (answerable):")
    for t, v in summary["by_question_type"].items(): print(f"  {t:12s} {v}")
    print(f"\nSaved: {out / 'per_question.csv'} and {out / 'summary.json'}")

if __name__ == "__main__":
    main()
