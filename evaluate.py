import argparse, json, time
from pathlib import Path
from rag import RAG, REFUSAL, ask_llm

def mean(values):
    return round(sum(values) / len(values), 3) if values else None

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--mode", choices=["dense", "hybrid"], default="dense")
ap.add_argument("--rerank", action="store_true")
ap.add_argument("--split", default="dev")
args = ap.parse_args()

rag = RAG(args.mode, args.rerank)
lines = Path("questions.jsonl").read_text(encoding="utf-8").splitlines()
rows = []
for q in [json.loads(x) for x in lines if x.strip()]:
    if q["split"] != args.split:
        continue
    start = time.time()
    out = rag.answer(q["question"])
    row = {"question": q["question"], "answer": out["answer"],
           "seconds": time.time() - start, "tokens": out["tokens"]}
    if q["answerable"]:
        pages = [(h["source"], h["page"]) for h in out["sources"]]
        gold = (q["source"], q["page"])
        row["hit"] = int(gold in pages)
        row["rr"] = 1 / (pages.index(gold) + 1) if gold in pages else 0
        verdict, _ = ask_llm(
            "You grade answers. Reply with one word: CORRECT or INCORRECT.",
            f"Question: {q['question']}\nReference: {q['answer']}\nAnswer: {out['answer']}")
        row["correct"] = int(verdict.upper().startswith("CORRECT"))
    else:
        row["refused"] = int(REFUSAL.lower() in out["answer"].lower())
    rows.append(row)

summary = {key: mean([r[key] for r in rows if key in r])
           for key in ["hit", "rr", "correct", "refused", "seconds", "tokens"]}
Path("results").mkdir(exist_ok=True)
Path(f"results/{args.name}.json").write_text(
    json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
print(summary)