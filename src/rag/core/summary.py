import json
from tqdm import tqdm

from rag.core.rag import client, get_text

def generate_summaries(input_file, output_file):
    with open(input_file) as f:
        docs = json.load(f)

    summarized_docs = []    

    knowledge_base_context = "This is documentation for Anthropic's, a frontier AI lab building Claude, an LLM that excels at a variety " \
    "of general purpose tasks. These docs contain model details and documentation on Anthropic's APIs."

    for doc in tqdm(docs, desc="Generating Summaries"):
        prompt = f"""
            You are tasked with creating a short summary of the following content from Anthropic's documentation.
            Context about the knowledge base:
            {knowledge_base_context}
            Content to summarize:
            Heading: {doc["chunk_heading"]}
            {doc["text"]}
            Please provide a brief summary of the above content in 2-3 sentences. The summary should capture the key points and be concise. We will be using it as a key part of our search pipeline when answering user queries about this content.
            Avoid using any preamble whatsoever in your response. Statements such as 'here is the summary' or 'the summary is as follows' are prohibited. You should get straight into the summary itself and be concise. Every word matters.
            """


        response = client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )

        summary = get_text(response)

        
        summarized_doc = {
            "chunk_link": doc["chunk_link"],
            "chunk_heading": doc["chunk_heading"],
            "text": doc["text"],
            "summary": summary,
        }
        
        summarized_docs.append(summarized_doc)

    with open(output_file, "w") as f:
        json.dump(summarized_docs, f, indent=2)


    print(f"Added Summaries to {output_file}")        