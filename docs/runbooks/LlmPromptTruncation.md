# LlmPromptTruncation

**Ticket.** The API detected likely prompt truncation in the last 15 minutes. Ollama can truncate excess prompt context without returning an HTTP error.

## Diagnose

1. Find the model and provider that reported truncation. Compare the time with context-token observations in Grafana and inspect a nearby generation trace. [LLM providers & cost](http://127.0.0.1:3000/d/ragwatch-llm) · [RAG pipeline](http://127.0.0.1:3000/d/ragwatch-pipeline)

   ```promql
   sum by (provider, model) (increase(llm_prompt_truncated_total{job="api"}[15m]))
   ```

2. Compare the rendered prompt length and reserved output to the model's effective context window. Check `RAGWATCH_OLLAMA_NUM_CTX` and the `generation.context_token_budget` and `generation.max_tokens` settings. [Retrieval configuration](../../config/retrieval.yaml)

## Recover

Trim the supplied context or correct the model context setting within available GPU capacity. Re-run a representative long ask and confirm its citations resolve and `llm_prompt_truncated_total` does not increase.
