"""
test_rag.py
Unit tests for PDF extraction, chunking, in-memory FAISS vector store, and session isolation.
"""

import io
import unittest
import numpy as np
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject, DictionaryObject

from pdf_processor import extract_pages_from_pdf, chunk_pages
from vector_store import build_vector_index, search_index


def create_in_memory_pdf(pages_text: list) -> bytes:
    """Helper that builds a valid multi-page PDF in memory using pypdf."""
    writer = PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)

        # Attach standard Helvetica font resources to the page
        font = DictionaryObject()
        font[NameObject("/Type")] = NameObject("/Font")
        font[NameObject("/Subtype")] = NameObject("/Type1")
        font[NameObject("/BaseFont")] = NameObject("/Helvetica")

        res = DictionaryObject()
        res_fonts = DictionaryObject()
        res_fonts[NameObject("/F1")] = font
        res[NameObject("/Font")] = res_fonts
        page[NameObject("/Resources")] = res

        # Add text content stream
        stream = DecodedStreamObject()
        safe_text = text.replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 72 712 Td ({safe_text}) Tj ET".encode("utf-8"))
        page[NameObject("/Contents")] = stream

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class MockEmbeddingModel:
    """Mock FastEmbed model providing deterministic vectors for testing."""
    def __init__(self, dim: int = 4):
        self.dim = dim

    def embed(self, texts):
        for text in texts:
            t_lower = text.lower()
            vec = np.zeros(self.dim, dtype=np.float32)
            if "apple" in t_lower or "fruit" in t_lower:
                vec[0] = 1.0
            elif "banana" in t_lower:
                vec[1] = 1.0
            elif "database" in t_lower or "faiss" in t_lower:
                vec[2] = 1.0
            else:
                # orthogonal noise with low norm
                vec[3] = 0.05
            yield vec


class TestPDFProcessor(unittest.TestCase):
    """Tests for PDF extraction and chunking."""

    def test_valid_pdf_extraction_and_metadata(self):
        """Test 1: Valid PDF extraction & page metadata preservation."""
        page1_text = "This is the primary section covering machine learning fundamentals and vector embeddings."
        page2_text = "The secondary section discusses nearest neighbor algorithms and inverted indexing systems."
        pdf_bytes = create_in_memory_pdf([page1_text, page2_text])

        pages = extract_pages_from_pdf(pdf_bytes, source_name="architecture_spec.pdf")

        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0]["page"], 1)
        self.assertEqual(pages[0]["source"], "architecture_spec.pdf")
        self.assertIn("machine learning", pages[0]["text"])

        self.assertEqual(pages[1]["page"], 2)
        self.assertEqual(pages[1]["source"], "architecture_spec.pdf")
        self.assertIn("nearest neighbor", pages[1]["text"])

    def test_empty_or_scanned_pdf_raises_value_error(self):
        """Test 2: Empty/scanned PDF raising a clear ValueError."""
        # PDF with insufficient extractable characters (< 50 chars)
        sparse_text = "Short text."
        pdf_bytes = create_in_memory_pdf([sparse_text])

        with self.assertRaises(ValueError) as ctx:
            extract_pages_from_pdf(pdf_bytes, source_name="empty_doc.pdf")
        self.assertIn(
            "No extractable text found. This PDF may be empty or scanned/image-only.",
            str(ctx.exception),
        )

        # Completely empty / invalid bytes
        with self.assertRaises(ValueError) as ctx_corrupt:
            extract_pages_from_pdf(b"not a valid pdf", source_name="corrupt.pdf")
        self.assertIn(
            "No extractable text found. This PDF may be empty or scanned/image-only.",
            str(ctx_corrupt.exception),
        )

    def test_chunking_parameter_validation(self):
        """Test chunking validation parameters."""
        dummy_pages = [{"page": 1, "source": "doc.pdf", "text": "Valid text content " * 10}]

        # chunk_size < 200 must fail
        with self.assertRaises(ValueError) as ctx:
            chunk_pages(dummy_pages, chunk_size=150, overlap=50)
        self.assertIn("chunk_size must be at least 200", str(ctx.exception))

        # negative overlap must fail
        with self.assertRaises(ValueError) as ctx:
            chunk_pages(dummy_pages, chunk_size=300, overlap=-10)
        self.assertIn("overlap must satisfy", str(ctx.exception))

        # overlap >= chunk_size must fail
        with self.assertRaises(ValueError) as ctx:
            chunk_pages(dummy_pages, chunk_size=300, overlap=300)
        self.assertIn("overlap must satisfy", str(ctx.exception))

    def test_chunking_page_boundary_retention(self):
        """Test 3: Page boundary retention during chunking."""
        sentence = "Vector databases provide sub-linear search latency for unstructured content. "
        p1_text = sentence * 12  # ~900 chars
        p2_text = "Page two focuses exclusively on reranking models and dense retrieval benchmarks. " * 8

        pages = [
            {"page": 1, "source": "guide.pdf", "text": p1_text},
            {"page": 2, "source": "guide.pdf", "text": p2_text},
        ]

        chunks = chunk_pages(pages, chunk_size=400, overlap=100)

        self.assertGreater(len(chunks), 2)
        # Verify that each chunk maps strictly to its own page
        p1_chunks = [c for c in chunks if c["page"] == 1]
        p2_chunks = [c for c in chunks if c["page"] == 2]

        self.assertTrue(len(p1_chunks) > 0)
        self.assertTrue(len(p2_chunks) > 0)
        self.assertEqual(len(p1_chunks) + len(p2_chunks), len(chunks))

        # Verify chunk structure
        for c in chunks:
            self.assertIn("chunk_id", c)
            self.assertIn("page", c)
            self.assertIn("source", c)
            self.assertIn("text", c)
            self.assertEqual(c["source"], "guide.pdf")


class TestVectorStoreAndIsolation(unittest.TestCase):
    """Tests for vector store indexing, similarity threshold filtering, and session isolation."""

    def setUp(self):
        self.embed_model = MockEmbeddingModel(dim=4)

    def test_retrieval_filtering_and_threshold(self):
        """Test 4a: FAISS retrieval filtering (invalid indices and score threshold)."""
        chunks = [
            {"chunk_id": 0, "page": 1, "source": "doc1.pdf", "text": "Crisp red apples grow in orchards."},
            {"chunk_id": 1, "page": 2, "source": "doc1.pdf", "text": "Bananas are rich in potassium and fiber."},
        ]

        index, indexed_chunks = build_vector_index(chunks, self.embed_model)
        self.assertIsNotNone(index)
        self.assertEqual(len(indexed_chunks), 2)

        # Relevant search for apples
        apple_hits = search_index(
            index, indexed_chunks, self.embed_model, query="Tell me about apples", top_k=2, min_score=0.30
        )
        self.assertEqual(len(apple_hits), 1)
        self.assertEqual(apple_hits[0]["page"], 1)
        self.assertIn("apples", apple_hits[0]["text"])
        self.assertGreaterEqual(apple_hits[0]["score"], 0.30)

        # Irrelevant search below threshold should return empty hit list
        irrelevant_hits = search_index(
            index, indexed_chunks, self.embed_model, query="Quantum mechanics and quantum computing", top_k=2, min_score=0.30
        )
        self.assertEqual(len(irrelevant_hits), 0)

    def test_session_isolation_between_instances(self):
        """Test 4b: Complete session isolation between separate index instances."""
        session_a_chunks = [
            {"chunk_id": 0, "page": 1, "source": "tenant_a.pdf", "text": "Confidential financial report for Tenant A."}
        ]
        session_b_chunks = [
            {"chunk_id": 0, "page": 1, "source": "tenant_b.pdf", "text": "Confidential clinical data for Tenant B."}
        ]

        index_a, chunks_a = build_vector_index(session_a_chunks, self.embed_model)
        index_b, chunks_b = build_vector_index(session_b_chunks, self.embed_model)

        self.assertIsNot(index_a, index_b)
        self.assertIsNot(chunks_a, chunks_b)

        # Query index_a; ensure no leakage from session B
        scores_a, indices_a = index_a.search(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), 1)
        self.assertEqual(indices_a[0][0], 0)
        self.assertEqual(chunks_a[indices_a[0][0]]["source"], "tenant_a.pdf")

        # Session B remains distinct
        scores_b, indices_b = index_b.search(np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), 1)
        self.assertEqual(indices_b[0][0], 0)
        self.assertEqual(chunks_b[indices_b[0][0]]["source"], "tenant_b.pdf")


if __name__ == "__main__":
    unittest.main()
