import pandas as pd
from rag.eval.plot import plot_performance
from rag.eval.eval_metrics import evaluate_retrieval, evaluate_end_to_end
from rag.core.rag import retrieve_base, answer_query, eval_data
from rag.db.db import VectorDB
import json
import os


os.makedirs("evaluation/csvs", exist_ok=True)
os.makedirs("evaluation/json_results", exist_ok=True)

with open("./src/rag/data/docs.json") as f :
    docs = json.load(f)

db = VectorDB("docs")
db.load_data(docs)

avg_precision, avg_recall, avg_mrr, f1, precisions, recalls, mrrs = evaluate_retrieval(
    retrieve_base, eval_data, db)

e2e_accuracy, e2e_results = evaluate_end_to_end(answer_query, db, eval_data)


df = pd.DataFrame(
    {
        "question": [item["question"] for item in eval_data],
        "retrieval_precision" : precisions,
        "retrieval_recall": recalls,
        "retrieval_mrr": mrrs,
        "e2e_correct": e2e_results
    }
)

df.to_csv("evaluation/csvs/evaluation_results_detailed.csv", index=False)
print("Detailed results saved to evaluation/csvs/evaluation_results_one.csv")

print(f"Average Recall: {avg_recall:.4f}")
print(f"Average MRR: {avg_mrr:.4f}")
print(f"Average F1: {f1:.4f}")
print(f"End-to-End Accuracy: {e2e_accuracy:.4f}")
# Save the results to a file
with open("evaluation/json_results/evaluation_results_one.json", "w") as f:
    json.dump(
        {
            "name": "Basic RAG",
            "average_precision": avg_precision,
            "average_recall": avg_recall,
            "average_f1": f1,
            "average_mrr": avg_mrr,
            "end_to_end_accuracy": e2e_accuracy,
        },
        f,
        indent=2,
    )
print(
    "Evaluation complete. Results saved to evaluation_results_one.json, evaluation_results_one.csv"
)

plot_performance()
