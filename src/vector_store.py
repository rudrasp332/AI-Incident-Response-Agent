
import sqlite3
import json
import math
import re
from pathlib import Path


DATABASE_DIR = Path("database")
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "incident_vectors.db"


# =====================================================
# 1. DATABASE CONNECTION
# =====================================================

def get_connection():

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# =====================================================
# 2. INITIALIZE DATABASE AND FTS5 INDEX
# =====================================================

def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS document_vectors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id INTEGER NOT NULL,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(source, chunk_id)
            )
        """)

        connection.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS document_fts
            USING fts5(
                content,
                source UNINDEXED,
                chunk_id UNINDEXED,
                tokenize='unicode61'
            )
        """)

        # Build the keyword index for documents already
        # saved by Layer 6.
        fts_count = connection.execute(
            "SELECT COUNT(*) FROM document_fts"
        ).fetchone()[0]

        if fts_count == 0:

            existing_rows = connection.execute("""
                SELECT id, chunk_id, source, content
                FROM document_vectors
            """).fetchall()

            for row in existing_rows:

                connection.execute("""
                    INSERT INTO document_fts
                    (rowid, content, source, chunk_id)
                    VALUES (?, ?, ?, ?)
                """, (
                    row["id"],
                    row["content"],
                    row["source"],
                    row["chunk_id"]
                ))

        connection.commit()


# =====================================================
# 3. SAVE EMBEDDINGS AND KEYWORD INDEX
# =====================================================

def save_embeddings(embedded_chunks):

    initialize_database()

    saved_count = 0

    with get_connection() as connection:

        for item in embedded_chunks:

            vector = item["embedding"]

            connection.execute("""
                INSERT INTO document_vectors
                (chunk_id, source, content, embedding)
                VALUES (?, ?, ?, ?)

                ON CONFLICT(source, chunk_id)
                DO UPDATE SET
                    content = excluded.content,
                    embedding = excluded.embedding
            """, (
                item["chunk_id"],
                item["source"],
                item["content"],
                json.dumps(vector)
            ))

            row = connection.execute("""
                SELECT id
                FROM document_vectors
                WHERE source = ? AND chunk_id = ?
            """, (
                item["source"],
                item["chunk_id"]
            )).fetchone()

            vector_id = row["id"]

            # Remove the old keyword record.
            connection.execute("""
                DELETE FROM document_fts
                WHERE rowid = ?
            """, (vector_id,))

            # Add the latest document content to FTS5.
            connection.execute("""
                INSERT INTO document_fts
                (rowid, content, source, chunk_id)
                VALUES (?, ?, ?, ?)
            """, (
                vector_id,
                item["content"],
                item["source"],
                item["chunk_id"]
            ))

            saved_count += 1

        connection.commit()

    return saved_count


# =====================================================
# 4. LOAD SAVED VECTORS
# =====================================================

def get_all_vectors():

    initialize_database()

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT chunk_id, source, content, embedding
            FROM document_vectors
        """).fetchall()

    results = []

    for row in rows:

        results.append({
            "chunk_id": row["chunk_id"],
            "source": row["source"],
            "content": row["content"],
            "embedding": json.loads(row["embedding"])
        })

    return results


# =====================================================
# 5. COSINE SIMILARITY
# =====================================================

def cosine_similarity(vector_a, vector_b):

    if len(vector_a) != len(vector_b):
        raise ValueError("Vector dimensions do not match.")

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(
        sum(a * a for a in vector_a)
    )

    magnitude_b = math.sqrt(
        sum(b * b for b in vector_b)
    )

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (
        magnitude_a * magnitude_b
    )


# =====================================================
# 6. SEMANTIC SEARCH
# =====================================================

def search_similar_chunks(query_embedding, top_k=3):

    stored_chunks = get_all_vectors()

    results = []

    for chunk in stored_chunks:

        score = cosine_similarity(
            query_embedding,
            chunk["embedding"]
        )

        results.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "content": chunk["content"],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]


# =====================================================
# 7. KEYWORD SEARCH USING SQLITE FTS5
# =====================================================

def search_keyword_chunks(query, top_k=5):

    initialize_database()

    # Extract safe search terms from the user's query.
    terms = re.findall(
        r"[A-Za-z0-9_.-]+",
        query
    )

    if not terms:
        return []

    # Search for any of the supplied terms.
    fts_query = " OR ".join(
        '"' + term.replace('"', '""') + '"'
        for term in terms
    )

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                rowid,
                chunk_id,
                source,
                content,
                bm25(document_fts) AS rank_score
            FROM document_fts
            WHERE document_fts MATCH ?
            ORDER BY rank_score ASC
            LIMIT ?
        """, (
            fts_query,
            top_k
        )).fetchall()

    results = []

    for row in rows:

        results.append({
            "chunk_id": int(row["chunk_id"]),
            "source": row["source"],
            "content": row["content"],
            "keyword_score": row["rank_score"]
        })

    return results


# =====================================================
# 8. HYBRID SEARCH USING RECIPROCAL RANK FUSION
# =====================================================

def hybrid_search(
    query,
    query_embedding,
    top_k=5,
    candidate_k=10,
    rrf_constant=60
):

    keyword_results = search_keyword_chunks(
        query,
        top_k=candidate_k
    )

    semantic_results = search_similar_chunks(
        query_embedding,
        top_k=candidate_k
    )

    combined = {}

    # Add keyword search rankings.
    for rank, result in enumerate(
        keyword_results,
        start=1
    ):

        key = (
            result["source"],
            result["chunk_id"]
        )

        combined[key] = {
            "source": result["source"],
            "chunk_id": result["chunk_id"],
            "content": result["content"],
            "hybrid_score": 1 / (
                rrf_constant + rank
            ),
            "keyword_rank": rank,
            "semantic_rank": None,
            "keyword_score": result["keyword_score"],
            "semantic_score": None
        }

    # Add semantic search rankings.
    for rank, result in enumerate(
        semantic_results,
        start=1
    ):

        key = (
            result["source"],
            result["chunk_id"]
        )

        if key not in combined:

            combined[key] = {
                "source": result["source"],
                "chunk_id": result["chunk_id"],
                "content": result["content"],
                "hybrid_score": 0.0,
                "keyword_rank": None,
                "semantic_rank": None,
                "keyword_score": None,
                "semantic_score": None
            }

        combined[key]["hybrid_score"] += (
            1 / (rrf_constant + rank)
        )

        combined[key]["semantic_rank"] = rank
        combined[key]["semantic_score"] = result["score"]

    final_results = list(combined.values())

    final_results.sort(
        key=lambda item: item["hybrid_score"],
        reverse=True
    )

    return final_results[:top_k]
