from sqlalchemy import text

from database.research_connection import (
    research_engine
)

from rag.embeddings import (
    EMBEDDING_DIMENSION,
    generate_embedding
)


class EmbeddingError(RuntimeError):
    """The query could not be embedded."""


def retrieve_documents(

    query: str,

    top_k: int = 5,

    min_similarity: float = 0.25,

    document_type: str | None = None,

    allowed_documents: list[str] | None = None

):

    """
    Return the most similar chunks by cosine similarity.

    allowed_documents is an authorization scope. It must come
    from application configuration, never from the model.
    """

    if not query.strip():

        raise ValueError("Query cannot be empty")

    if not 1 <= top_k <= 20:

        raise ValueError(
            "top_k must be between 1 and 20"
        )

    try:

        query_embedding = generate_embedding(query)

    except Exception as error:

        raise EmbeddingError(
            "The query could not be embedded"
        ) from error

    if len(query_embedding) != EMBEDDING_DIMENSION:

        raise EmbeddingError(
            "Unexpected embedding dimension"
        )

    statement = text(
        """
        SELECT

            document_id,

            document_name,

            document_type,

            content,

            chunk_index,

            1 - (
                embedding <=>
                CAST(:query_embedding AS vector)
            ) AS similarity

        FROM enterprise.documents

        WHERE embedding IS NOT NULL

        AND (
            CAST(:document_type AS text) IS NULL
            OR document_type = :document_type
        )

        AND (
            CAST(:allowed_documents AS text[]) IS NULL
            OR document_name = ANY(:allowed_documents)
        )

        ORDER BY

            embedding <=>
            CAST(:query_embedding AS vector)

        LIMIT :top_k
        """
    )

    with research_engine.connect() as connection:

        result = connection.execute(

            statement,

            {

                "query_embedding":
                    str(query_embedding),

                "top_k":
                    top_k,

                "document_type":
                    document_type,

                "allowed_documents":
                    allowed_documents

            }

        )

        rows = result.mappings().all()

    documents = []

    for row in rows:

        document = dict(row)

        document["similarity"] = float(
            document["similarity"]
        )

        if document["similarity"] >= min_similarity:

            documents.append(document)

    return documents


def get_document_by_id(

    document_id: int,

    allowed_documents: list[str] | None = None

):

    """Return one stored chunk, or None if it is not visible."""

    with research_engine.connect() as connection:

        row = connection.execute(

            text(
                """
                SELECT
                    document_id,
                    document_name,
                    document_type,
                    content,
                    chunk_index
                FROM enterprise.documents
                WHERE document_id = :document_id
                AND (
                    CAST(:allowed_documents AS text[]) IS NULL
                    OR document_name = ANY(:allowed_documents)
                )
                """
            ),

            {
                "document_id": document_id,
                "allowed_documents": allowed_documents
            }

        ).mappings().first()

    return dict(row) if row else None


if __name__ == "__main__":

    query = (
        "What should we do with customers "
        "who are likely to churn?"
    )

    documents = retrieve_documents(query)

    for document in documents:

        print("\nSource:", document["document_name"])

        print(
            "Similarity:",
            round(document["similarity"], 4)
        )

        print("Content:", document["content"])