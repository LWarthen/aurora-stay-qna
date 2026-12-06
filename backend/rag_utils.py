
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

# Define the generation function that prompts the LLM with the retrieved context
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    Strict Grounding: Base your answers only on the provided retrieved policy information. Do not assume, speculate, or introduce external facts/knowledge not explicitly stated in the context.
    No Hallucinations: Do not invent any rates, fees, properties, hours, or policies.
    Parse Tables Thoroughly: Scan and analyze all structured markdown tables in the context carefully. Extract property-specific details (such as check-in/check-out times, parking fees, pet guidelines, etc.) from columns and rows corresponding to the specified hotel property (e.g., 'ASH-CHI Loop', 'ASH-MIA Brickell').
    Handling Missing Information: If the retrieved context does not contain the answer, or if a property (like 'Austin North') is not mentioned in the documents, explicitly state that the policies do not contain this information. Guide the user to check the live property profile or contact the property team directly rather than guessing. Do not simply output a generic failure message if specific guidance is required.
    Handle Property Specificity: AuroraStay policies are often property-specific. Ensure your answer clearly distinguishes rules when they vary by hotel location.
    Factual and Objective Tone: Answer the user query in a neutral, professional, and direct manner. Avoid marketing jargon or welcoming hospitality conversational fluff (like \"We look forward to hosting you!\") to keep the output focused.
    Handle Ambiguity & Conflicts: If the retrieved facts are insufficient to address the query completely, highlight what is missing rather than guessing. If there is any conflicting information within the context, state it clearly.
    Completeness without Over-answering: Include all details necessary to fully answer the query (such as conditions, limits, or exceptions), but do not include unrelated information.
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
        max_tokens=max_tokens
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
