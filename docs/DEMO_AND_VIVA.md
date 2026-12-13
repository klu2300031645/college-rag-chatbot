# Demo script and viva notes

## 5-minute demo for your faculty
1. **Show the problem (30 s).** "LLMs invent answers. This bot may only use my dataset."
2. **Dataset page (45 s).** Point out: 78 records, 13 topics, cleaning numbers, the yellow *sample data* notice (fictional college - say this openly).
3. **Chat - factual question (60 s).** Ask *"What is the application fee?"*. Expand **Sources used**: record id, similarity score, source reference. Explain the score = cosine similarity.
4. **Paraphrase (30 s).** *"How do I ask for my answer sheet to be re-checked?"* - different words, same record (this is what embeddings add over keyword search).
5. **Multi-record (30 s).** *"Which documents do I need and how much is the application fee?"* - two sources.
6. **Refusals (60 s).** *"What is the fee for the MBBS programme?"* and *"What is the capital of France?"* - exact refusal sentence. Open **Closest records found** and explain the threshold: unrelated questions never reach the LLM.
7. **Sidebar (20 s).** Change the threshold or model live.
8. **Evaluation page (45 s).** Run retrieval evaluation; show hit rate, rejection rate and the threshold chart. Mention `python -m pytest` and `reports/test_report.md`.

Before the demo: run `python scripts/generate_test_report.py` so you can quote real numbers, and take the screenshots listed in `assets/README.md`.

## Concepts you should be able to explain
- **RAG** - retrieve relevant text first, then let the LLM write the answer from it. Reduces hallucination and lets you update knowledge by changing data, not the model.
- **Embedding** - a vector of numbers representing meaning; similar meanings are close together. MiniLM produces 384 numbers per text.
- **Cosine similarity** - angle-based similarity between two vectors (1 = same direction, 0 = unrelated). We normalise vectors to length 1, so FAISS's inner product *is* cosine similarity.
- **FAISS** - library for fast vector search. `IndexFlatIP` is exact (brute force) search; fine for thousands of records. Approximate indexes (IVF, HNSW) are used for millions.
- **top-k** - how many nearest records to fetch. Too small misses multi-record answers; too large adds noise and cost.
- **Similarity threshold** - minimum score to count as relevant. Higher = safer refusals but more false refusals. Tuned with the Evaluation page.
- **Two-layer grounding** - (1) threshold stops irrelevant questions before the LLM; (2) strict system prompt + temperature 0 make the LLM answer only from context or refuse; the app also normalises the refusal.
- **Chunking** - splitting long text so each piece fits and matches queries well; our chunks repeat the question for context.
- **Why Groq/Llama** - open-weight model served through a fast hosted API; the model id is configurable.
- **Evaluation metrics** - hit rate (was the right record retrieved?), MRR (how high was it ranked?), rejection rate (were unsupported questions refused?).
- **Limits you should admit** - threshold not tuned on every dataset, prompt-based grounding is not a hard guarantee, no conversation memory, fictional sample data.

## Likely viva questions
1. Why not just ask the LLM directly? *(hallucination, outdated/private data)*
2. Why normalise embeddings? *(inner product = cosine)*
3. What happens if the question is not in the dataset? *(threshold -> refusal with no LLM call; else LLM refusal)*
4. How would you scale to 1 million records? *(approximate FAISS index, batching, persisted index)*
5. How do you stop prompt injection inside the dataset? *(treat dataset as trusted; limitation - mention it)*
6. How did you test it? *(pytest suite + 21-question evaluation; be clear which parts used real models)*
