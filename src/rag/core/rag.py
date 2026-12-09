import os
import json 

import matplotlib.pyplot as plt
from tqdm import tqdm
from rag.db.db import VectorDB
from rag.db.summary_index_db import SummarIndexedVectorDB
from rag.model.model import client, get_text

print(os.getcwd())

with open("./src/rag/data/docs_eval_dataset.json") as f :
    eval_data = json.load(f)


with open("./src/rag/data/docs.json") as f :
    docs = json.load(f)

with open('./src/rag/data/summary_indexed_docs.json') as f:
    summary_indexed_docs = json.load(f)

db = VectorDB("docs")
db.load_data(docs)

summary_indexed_db = SummarIndexedVectorDB("SummaryIndexedDB")
summary_indexed_db.load_data(summary_indexed_docs)

level3db = SummarIndexedVectorDB("anthropic_docs_v3")
level3db.load_data(summary_indexed_docs)

def retrieve_base(query, db):
    results = db.search(query, k=3)
    context = ""
    for result in results:
        chunk = result["metadata"]
        context += f"\n{chunk['text']}\n"

    return results, context

def answer_query(query, db):
    documents, context = retrieve_base(query, db)    
    prompt = f"""
    You have been tasked with helping us to answer the following query:
    <query>
    {query}
    </query>
    You have access to the following documents which are meant to provide context as you answer the query:
    <documents>
    {context}
    </documents>
    Please remain faithful to the underlying context, and only deviate from it if you are 100% sure that you know the answer already.
    Answer the question now, and avoid providing preamble such as 'Here is the answer', etc
    """   

    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=2500,
        messages=[{"role": "user", "content": prompt}]
    ) 


    return get_text(response)


def retrieval_level_two(query, db):
    results = db.search(query, k=3)
    context = ""
    for result in results:
        chunk = result["metadata"]
        context += f"\n <document> \n {chunk['chunk_heading']}\n\nText\n {chunk['text']} \n\nSummary: \n {chunk['summary']} \n </document> \n"

    return results, context    

def answer_query_level_two(query, db):
    documents, context = retrieval_level_two(query, db)
    prompt = f"""
    You have been tasked with helping us to answer the following query:
    <query>
    {query}
    </query>
    You have access to the following documents which are meant to provide context as you answer the query:
    <documents>
    {context}
    </documents>
    Please remain faithful to the underlying context, and only deviate from it if you are 100% sure that you know the answer already.
    Answer the question now, and avoid providing preamble such as 'Here is the answer', etc
    """
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=2500,
        messages=[{"role": "user", "content": prompt}],
    )
    return get_text(response)

def rerank_results(query, results, k=5) -> list[dict]:
    if not results:
        return []

    summaries = []
    print(len(results))

    for i, result in enumerate(results):
        summary = f"[{i}] Document Summary: {result['metadata']['summary']}"
        summaries.append(summary)

    joined_summaries = "\n\n".join(summaries)    
    prompt = f"""
    Query: {query}
    You are about to be given a group of documents, each preceded by its index number in square brackets. Your task is to select the only {k} most relevant documents from the list to help us answer the query.
    <documents>
    {joined_summaries}
    </documents>
    Output only the indices of {k} most relevant documents in order of relevance, separated by commas, enclosed in XML tags here:
    <relevant_indices>put the numbers of your indices here, seeparted by commas</relevant_indices>
    """
    try:
        response = client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
            stop_sequences=["</relevant_indices>"],
        )

        response_text = get_text(response)
        indices_str = response_text.split("<relevant_indices>")[-1].strip()
        relevant_indices = []

        for idx in indices_str.split(","):
            try:
                relevant_indices.append(int(idx.strip()))
            except ValueError:
                continue

        print(indices_str)
        print(relevant_indices)

        if len(relevant_indices) == 0:
            relevant_indices = list(range(min(k, len(results))))

        relevant_indices = [idx for idx in relevant_indices if 0 <= idx < len(results)]

        reranked_results = [results[idx] for idx in relevant_indices[:k]]

        for i, result in enumerate(reranked_results):
            result["relevance_score"] = (100 - i)

        return reranked_results            
    except Exception as e:
        print(f"An error occurred during reranking: {str(e)}")
        # Fall back to returning the top k results without reranking
        return results[:k]

def retrieve_advanced(query, db, k=3, initial_k=20):
    initial_result = db.search(query, k=initial_k)

    reranked_results = rerank_results(query, results=initial_result, k=k)

    new_context = ""
    for result in reranked_results:
        chunk = result["metadata"]
        new_context += (
            f"\n <document> \n {chunk['chunk_heading']}\n\n{chunk['text']} \n </document> \n"
        )
    return reranked_results, new_context



def answer_query_advanced(query, db):
    documents, context = retrieve_advanced(query, db)
    prompt = f"""
    You have been tasked with helping us to answer the following query:
    <query>
    {query}
    </query>
    You have access to the following documents which are meant to provide context as you answer the query:
    <documents>
    {context}
    </documents>
    Please remain faithful to the underlying context, and only deviate from it if you are 100% sure that you know the answer already.
    Answer the question now, and avoid providing preamble such as 'Here is the answer', etc
    """
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=2500,
        messages=[{"role": "user", "content": prompt}],
    )
    return get_text(response)