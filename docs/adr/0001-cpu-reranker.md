# 0001 · CPU reranker for the serving pipeline

RAGWatch runs on a workstation where retrieval shares time and memory with
Ollama. The initial fp32 MiniLM configuration approached the two-second reranker
timeout. Its measured p95 was 1.98 s in the offline comparison.

The serving configuration uses the int8 ONNX MiniLM variant, a 256-token maximum,
a 20-candidate pool and a batch size of 16. Its p95 was 472 ms over 20 curated
requests in Docker. It retained the cross-encoder stage within the serving
latency budget.

The curated MRR@10 was lower than hybrid retrieval without reranking. The
retrieval gate therefore measures future configurations against the checked-in
serving baseline, and the evaluation documents the curated trade-off.
[Retrieval configuration](../../config/retrieval.yaml) · [Evaluation](../../README.md#retrieval-evaluation)
