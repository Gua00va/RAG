from collections.abc import Callable
from typing import Any
from tqdm import tqdm
from rag.model.model import client, get_text
import logging
import re


def calculate_mrr(retrieved_links: list[str], correct_links: set[str]) -> float:
    for i, link in enumerate(retrieved_links, 1):
        if link in correct_links:
            return 1/i

    return 0

def evaluate_retrieval(
    retrieval_function: Callable, evaluation_data: list[dict[str, Any]],
    db: Any
) -> tuple[float, float, float, float, list[float], list[float], list[float]] :
    precisions = []
    recalls = []
    mrrs = [] 

    for i, item in enumerate(tqdm(evaluation_data, desc="Evaluation Retrieval")):
        try:
            retrieved_chunks, _ = retrieval_function(item["question"], db)
            retrieved_links = [
                chunk["metadata"].get("chunk_link",
                chunk["metadata"].get("url", ""))
                for chunk in retrieved_chunks
            ]
        except Exception as e:
            logging.error(f"Error in Retrieval Function : {e}")
            retrieved_links = []  # score a failed question as 0 so rows stay aligned

        correct_links = set(item["correct_chunks"])     
        true_positives = len(set(retrieved_links) & correct_links)
        precision = true_positives / len(retrieved_links) if retrieved_links else 0
        recall = true_positives / len(correct_links) if correct_links else 0
        mrr = calculate_mrr(retrieved_links, correct_links)

        precisions.append(precision)
        recalls.append(recall)
        mrrs.append(mrr)


        if (i+1) % 10 == 0:
                        print(
                f"Processed {i + 1}/{len(evaluation_data)} items. Current Avg Precision: {sum(precisions) / len(precisions):.4f}, Avg Recall: {sum(recalls) / len(recalls):.4f}, Avg MRR: {sum(mrrs) / len(mrrs):.4f}"
            )

    avg_precision = sum(precisions) / len(precisions) if precisions else 0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0
    avg_mrr = sum(mrrs) / len(mrrs) if mrrs else 0

    f1 = ( 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
    if (avg_precision + avg_recall) > 0 else 0)

    return avg_precision, avg_recall, avg_mrr, f1, precisions, recalls, mrrs


def evaluate_end_to_end(answer_query_function, db, eval_data):
    correct_answers = 0
    results = []
    total_questions = len(eval_data)

    for i, item in enumerate(tqdm(eval_data, desc="Evaluating End-to-End")):
        query = item["question"]
        correct_answer = item["correct_answer"]
        generated_answer = answer_query_function(query, db)

        prompt = f"""
        You are an AI assistant tasked with evaluating the correctness of answers to questions about Anthropic's documentation.
        Question: {query}
        Correct Answer: {correct_answer}
        Generated Answer: {generated_answer}
        Is the Generated Answer correct based on the Correct Answer? You should pay attention to the substance of the answer, and ignore minute details that may differ.
        Small differences or changes in wording don't matter. If the generated answer and correct answer are saying essentially the same thing then that generated answer should be marked correct.
        However, if there is any critical piece of information which is missing from the generated answer in comparison to the correct answer, then we should mark this as incorrect.
        Finally, if there are any direct contradictions between the correect answer and generated answer, we should deem the generated answer to be incorrect.
        Respond in the following XML format:
        <evaluation>
        <content>
        <explanation>Your explanation here</explanation>
        <is_correct>true/false</is_correct>
        </content>
        </evaluation>
        """

        try:
            response = client.messages.create(
                model="claude-sonnet-5-5",
                max_tokens=2500,
                messages=[{"role": "user", "content": prompt}],
                stop_sequences=["</evaluation>"]
            )

            response_text = get_text(response)
            print(response_text)

            match = re.search(r"<is_correct>(.*?)</is_correct>", response_text, re.DOTALL)
            if match is None:
                raise ValueError("no <is_correct> tag in judge response")
            is_correct = match.group(1).strip().lower() == "true"

            if is_correct:
                correct_answers += 1
            results.append(is_correct)
            
             
            logging.info(f"Question {i + 1}/{total_questions}: {query}")
            logging.info(f"Correct: {is_correct}")
            logging.info("---")

        except ValueError as e:
            logging.error(f"Response parsing Error : {e}")
            is_correct = "true" in response_text.lower()
            results.append(is_correct)
        except Exception as e:
            logging.error(f"Unexpected error : {e}")
            results.append(False)

        if (i+1) % 10 == 0:
            current_accuracy = correct_answers / (i + 1)
            print(
                f"Processed {i + 1}/{total_questions} questions. Current Accuracy: {current_accuracy:.4f}"
            )    
             
    accuracy = correct_answers / total_questions
    return accuracy, results             


