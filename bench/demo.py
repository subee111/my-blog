"""TODO 1: run the blog post's example with the real embedding model."""
from hybrid_retriever import HybridRetriever

DOCS = [
    "Error E1047 occurs when the payment gateway times out.",
    "Our refund policy allows returns within 30 days of purchase.",
    "To reset your password, click 'Forgot password' on the login page.",
    "Customers can get their money back if they return items within a month.",
    "The payment service may fail when the network connection is slow.",
]
QUERIES = ["what does error E1047 mean", "can I get a refund?"]


def main() -> None:
    retriever = HybridRetriever(DOCS)
    for query in QUERIES:
        print(f"\nQuery: {query}")
        for result in retriever.search(query, top_k=2):
            print(f"  [{result.score}] {result.text}")


if __name__ == "__main__":
    main()
