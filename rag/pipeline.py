from config.llm import get_llm

from rag.retriever import retrieve_documents

from rag.prompt import RAG_PROMPT


def format_context(documents):

    context_parts = []

    for index, document in enumerate(
        documents,
        start=1
    ):

        context_parts.append(

            f"""
[S{index}]

Source: {document['document_name']}

Chunk: {document['chunk_index']}

Content:
{document['content']}
            """

        )

    return "\n\n".join(context_parts)


def answer_question(question: str):

    documents = retrieve_documents(

        query=question,

        top_k=5,

        min_similarity=0.25

    )

    if not documents:

        return {

            "question": question,

            "answer": (
                "I could not find sufficient "
                "information in the knowledge base."
            ),

            "sources": []

        }

    context = format_context(documents)

    llm = get_llm()

    chain = RAG_PROMPT | llm

    response = chain.invoke({

        "question": question,

        "context": context

    })

    sources = []

    for index, document in enumerate(
        documents,
        start=1
    ):

        sources.append({

            "source_id": f"S{index}",

            "document_name":
                document["document_name"],

            "chunk_index":
                document["chunk_index"],

            "similarity":
                round(document["similarity"], 4)

        })

    return {

        "question": question,

        "answer": response.content,

        "sources": sources

    }


if __name__ == "__main__":

    question = input(
        "Enter your business question: "
    )

    result = answer_question(question)

    print("\nANSWER:\n")

    print(result["answer"])

    print("\nRETRIEVED SOURCES:\n")

    for source in result["sources"]:

        print(source)