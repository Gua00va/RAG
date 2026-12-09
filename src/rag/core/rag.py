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