from transformers import pipeline

# Use a small generative model
generator = pipeline("text2text-generation", model="google/flan-t5-base")

def ask_llm(question, context):
    prompt = f"Answer the question based on the context.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
    result = generator(prompt, max_length=200)
    return result[0]["generated_text"]

if __name__ == "__main__":
    context = """
    Large Language Models (LLMs) are deep learning models trained on enormous text datasets.
    Retrieval-Augmented Generation (RAG) combines document retrieval with an LLM to improve accuracy.
    """
    question = "What is RAG?"
    answer = ask_llm(question, context)
    print("Q:", question)
    print("A:", answer)




# import os
# from openai import OpenAI

# api_key = os.getenv("OPENAI_API_KEY")
# if not api_key:
#     raise RuntimeError("OPENAI_API_KEY not set")

# client = OpenAI(api_key=api_key)

# response = client.responses.create(
#     model="gpt-4o-mini",   # or "gpt-4o"
#     input="Write a poem about the beauty of nature."
# )

# print(response.output_text)
