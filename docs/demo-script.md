# Three-minute demo guide

1. **Show exact retrieval.** Ask `How many working days before planned time off should I ask?` with `--retrieval keyword` and point out the cited section and source lines.
2. **Show a wording variation.** Ask `What should I report when my work computer stops functioning?` with keyword mode, then repeat with `--retrieval hybrid`. Compare the retrieved sections and explain why embeddings can connect “computer” with “laptop.”
3. **Show evidence limits.** Ask `What is the annual performance bonus amount?` and inspect the abstention flag and lack of a cited answer.
4. **Show the integration surface.** Start the API, open `/docs`, and send a query to `POST /query`.
5. **Show measurement.** Run `evaluate.py` in keyword and hybrid modes, then discuss a failure rather than claiming the small benchmark proves reliability.

The semantic and hybrid demonstrations require the `embeddinggemma` model to be pulled in Ollama.
