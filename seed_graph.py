"""
Seed the LightRAG graph with controlled test facts.
"""

import asyncio

from gfm import GraphFoundationModel


async def main() -> None:
    rag_model = GraphFoundationModel()
    await rag_model.initialize()

    test_facts = [
        "The project deadline is March 15.",
        "The project deadline is March 15th.",
        "Alice is enrolled in CS298.",
        "Bob is enrolled in CS298.",
    ]

    for text in test_facts:
        print(f"Inserting: {text}")
        await rag_model.insert(text)
        print("Success")


if __name__ == "__main__":
    asyncio.run(main())
