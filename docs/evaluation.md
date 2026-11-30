# Evaluation notes

`evals/benchmark.jsonl` stores one JSON object per case:

```json
{"id":"leave_notice","question":"How many working days before planned time off should an employee ask?","answerable":true,"expected_sources":["sample_handbook.md"],"expected_sections":["Flexible time off"]}
```

The benchmark includes exact wording, paraphrase-style questions, policy facts, and unanswerable cases. Add cases before changing retrieval or prompts, and preserve expected source labels so comparisons remain meaningful.

## Metrics

- **Answerable retrieval recall@k:** fraction of answerable cases where an expected section appears in top-k (or an expected source file when no section label is given).
- **Answerability accuracy:** fraction where the model's abstention flag matches the answerable label.
- **Unsupported precision/recall:** precision and recall for abstaining on unsupported cases.

These metrics answer different questions. Retrieval recall can be high while generated answers are wrong; answerability metrics can look good while supported answers lack citations. Review per-case output and source passages. The benchmark is small and should not be presented as a statistically meaningful quality claim.
