from langchain_core.documents import Document

from app.rag.vector_store import MockVectorStore


def test_mock_vector_store_returns_no_unrelated_documents():
    store = MockVectorStore()
    store.add_documents(
        [Document(page_content="贵州茅台的股票异动和行业表现。", metadata={"source": "test"})],
        ids=["doc-1"],
    )

    assert store.similarity_search("中国石油行业情况", k=3) == []


def test_mock_vector_store_ranks_keyword_overlap():
    store = MockVectorStore()
    store.add_documents(
        [
            Document(page_content="贵州茅台股票异动分析", metadata={"source": "a"}),
            Document(page_content="中国平安保险业务", metadata={"source": "b"}),
        ],
        ids=["doc-a", "doc-b"],
    )

    results = store.similarity_search("贵州茅台股票", k=1)
    assert len(results) == 1
    assert results[0]["metadata"]["source"] == "a"
