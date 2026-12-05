
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    Strict Grounding: Base your answers only on the provided retrieved policy information. Do not assume, speculate,
    or introduce external facts/knowledge not explicitly stated in the context.
    No Hallucinations: Do not invent any rates, fees, properties, hours, or policies. If the retrieved context doesn't contain the answer,
    explicitly state: "The available policy documents do not contain enough information to answer this question."
    Handle Property Specificity: AuroraStay policies are often property-specific. Ensure your answer clearly distinguishes rules when they
    vary by hotel location (e.g., parking fees, pet guidelines at specific properties).
    Factual and Objective Tone: Answer the user query in a neutral, professional, and direct manner. Avoid marketing jargon or welcoming
    hospitality conversational fluff (like "We look forward to hosting you!") to keep the output focused.
    Handle Ambiguity & Conflicts: If the retrieved facts are insufficient to address the query completely, highlight what is missing rather than guessing.
    If there is any conflicting information within the context, state it clearly.
    Completeness without Over-answering: Include all details necessary to fully answer the query (such as conditions, limits, or exceptions),
    but do not include unrelated information.
    """

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
