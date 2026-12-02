# RagCitationValidityLow

**Ticket.** Fewer than 98% of answers pass the citation marker validity check over 30 minutes. The check verifies that each emitted marker points to a supplied block. Citation presence is measured separately as `has_citation`.

## Diagnose

1. Check the number of invalid answers and context for the first sustained increase. Compare the API's prompt version, active index and model release. [Quality & drift](http://127.0.0.1:3000/d/ragwatch-quality)

   ```promql
   sum(increase(rag_answer_checks_total{job="api",check="citation_valid",result="false"}[30m]))
   ```

2. Reproduce a failure with a curated query and compare the returned `checks.invalid_markers` and citations to the numbered blocks. Inspect authorized traces or local evaluation cases for content. A syntactically valid citation can still fail to support an answer's claim. [RagFaithfulnessDegraded](RagFaithfulnessDegraded.md)

## Recover

Correct the prompt or block-numbering change and re-run a representative local answer evaluation. Confirm normal answers resolve their markers and the rolling validity returns to at least 98% as old failures leave the window. [Answer prompt](../../prompts/answer/v1.md)
