# College RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions **only** from a supplied dataset (a college FAQ).
If the dataset does not contain the answer it replies exactly:

> I could not find this information in the provided dataset.

> **About the data:** `data/college_faq.csv` describes a **fictional** college ("Greenfield Institute of Technology").
> Every row is labelled `SAMPLE - fictional data`. It is not verified information about any real college.
> You can upload a real dataset from the app (see [Upload your own dataset](#upload-your-own-dataset)).

## 1. Problem statement
Large language models answer fluently but can invent facts. For a college helpdesk that is unacceptable: a wrong fee or
deadline is worse than no answer. This project grounds an LLM in a dataset and forces it to refuse when the dataset has no answer.

## 2. Objectives
- Load and clean a CSV/JSON dataset (missing values, duplicates, validation).
- Embed every record and search it semantically with FAISS.
- Send **only** the retrieved records and the question to a Llama model on Groq.
- Show sources and similarity scores so every answer can be verified.
- Refuse unsupported and unrelated questions, without using the model's general knowledge.

## 3. Technology stack
| Part | Technology |
|---|---|
| Language | Python 3.10 - 3.12 |
| Data | Pandas |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` (384 dimensions) |
| Vector database | FAISS (`IndexFlatIP`, cosine similarity on normalised vectors) |
| LLM | Llama via the Groq API (model is configurable) |
| UI | Streamlit |
| Config | python-dotenv (`.env`) |
| Tests | pytest |

## 4. How the RAG pipeline works (simple explanation)
1. **Load** - Pandas reads the CSV/JSON, trims text, drops empty and duplicate rows, checks the columns.
2. **Prepare documents** - each row becomes one text document: `Category / Question / Answer` (long answers are split into chunks that repeat the question). The original id and source are kept.
3. **Embed** - the Sentence-Transformers model turns every document into a 384-number vector that captures its meaning.
4. **Index** - the vectors are stored in a FAISS index for fast similarity search.
5. **Retrieve** - the user's question is embedded the same way; FAISS returns the `top-k` most similar records with a cosine score.
6. **Threshold guard** - records scoring below `SIMILARITY_THRESHOLD` are discarded. If none are left, the bot answers with the refusal sentence **without calling the LLM at all**.
7. **Generate** - the surviving records plus the question go to Llama on Groq under a strict system prompt (answer ONLY from the context, otherwise reply with the refusal sentence). Temperature is 0.
8. **Second guard** - if the model replies with the refusal sentence, the app shows exactly that sentence and hides the sources.
9. **Show sources** - the UI lists the records used, their ids, categories, similarity scores and source references.

```
User question
   -> Embedding model (all-MiniLM-L6-v2)
   -> FAISS vector index -> top-k records + cosine scores
   -> threshold guard ---- nothing relevant ----> "I could not find this information in the provided dataset."
   -> LLM prompt (strict system prompt + retrieved context + question) -> Groq / Llama
   -> grounded answer (or refusal) -> Streamlit UI with sources
```

## 5. Project structure
```
college-rag-chatbot/
|-- app.py                    Streamlit app (Chat, Dataset, Evaluation pages)
|-- config.py                 settings from .env, system prompt, refusal sentence
|-- requirements.txt
|-- .env.example              template for your secrets (copy to .env)
|-- .gitignore                keeps .env out of git
|-- README.md
|-- .streamlit/config.toml    dark theme
|-- data/
|   |-- college_faq.csv       78-record sample dataset (fictional college)
|   `-- eval_questions.csv    21 evaluation questions
|-- src/
|   |-- data_loader.py        step 1: load, validate, clean
|   |-- document_processor.py step 2: rows -> documents / chunks
|   |-- embeddings.py         step 3: Sentence-Transformers wrapper
|   |-- vector_store.py       step 4: FAISS index
|   |-- retriever.py          step 5: top-k + similarity threshold
|   |-- llm.py                steps 6-7: Groq client, strict prompt, error handling
|   |-- rag_pipeline.py       glue + refusal guards
|   `-- evaluation.py         retrieval and answer evaluation
|-- scripts/generate_test_report.py   runs the 21 questions and writes the report
|-- tests/                    pytest suite
|-- reports/test_report.md    test report
|-- docs/DEMO_AND_VIVA.md     demo script and viva notes
`-- assets/                   put your screenshots here
```

## 6. Installation (Windows, PowerShell)
Install Python 3.10-3.12 from python.org (tick "Add python.exe to PATH"). Then:

```powershell
cd college-rag-chatbot
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `venv\Scripts\activate.bat` in Command Prompt.
The first install downloads PyTorch (a few hundred MB). macOS/Linux: use `python3 -m venv venv` and `source venv/bin/activate`.

## 7. Groq API key
1. Create a free account at <https://console.groq.com> and open **API Keys** (<https://console.groq.com/keys>).
2. Click **Create API Key** and copy it (it starts with `gsk_`).
3. Copy the template and edit it:
   ```powershell
   copy .env.example .env
   notepad .env
   ```
4. Replace `your_groq_api_key_here` with your key and save. **Never share `.env` or commit it** - it is listed in `.gitignore`.
5. `GROQ_MODEL` defaults to `llama-3.3-70b-versatile` (also available at the time of writing: `llama-3.1-8b-instant`). Groq retires models from time to time; if you see a "model not available" message, click **Fetch available models** in the sidebar or check <https://console.groq.com/docs/models> and update `GROQ_MODEL`.

The key is read only on the server side from `.env`; it is never shown in the interface.

## 8. Run
```powershell
streamlit run app.py
```
Open <http://localhost:8501>. The first start downloads the embedding model (~90 MB) once.

## 9. Upload your own dataset
Go to **Dataset** in the sidebar and upload a `.csv` or `.json` file.
- Required columns: `question`, `answer`
- Optional columns: `id`, `category`, `source`, `data_status`

The app validates the columns, removes empty and duplicate rows, shows the cleaning numbers, rebuilds the FAISS index and clears the chat.
Use **Back to sample dataset** to return. A blank template can be downloaded on the same page.

## 10. Example questions
Answers below come from the dataset records (the chatbot should say the same thing in its own words):

| Question | Answer in the dataset | Source id |
|---|---|---|
| What is the application fee? | Rs 1,000 general, Rs 500 reserved category | FAQ-016 |
| What are the library timings? | Mon-Sat 8:30 AM - 8:00 PM; until 11 PM during exams; closed Sunday | FAQ-059 |
| How do I ask for my answer sheet to be re-checked? (paraphrase) | Apply within 7 days via the portal; Rs 1,000 per paper | FAQ-045 |
| What is the fee for the MBBS programme? | *Refusal: not in the dataset* | - |
| What is the capital of France? | *Refusal: unrelated* | - |

More are listed in `data/eval_questions.csv`.

## 11. Testing
```powershell
python -m pytest -q                 # unit + UI smoke tests, works offline
python -m pytest -m integration -v  # real embedding model + live Groq (needs internet and .env)
python scripts/generate_test_report.py   # runs the 21 questions and writes reports/test_report.md
```
The unit tests use a small stand-in embedder and fake LLMs so that they are fast and offline; they check the logic of the pipeline, not the quality of the real models.
The **Evaluation** page in the app shows retrieval accuracy (hit rate, MRR, rejection rate) and a threshold trade-off chart, and can run the full answer evaluation.
See `reports/test_report.md` for the current state of the report.

## 12. Settings
| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | - | your Groq key |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Llama model id |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-Transformers model |
| `TOP_K` | `4` | records retrieved (1-10) |
| `SIMILARITY_THRESHOLD` | `0.30` | minimum cosine similarity (0-1) |

top-k and threshold can also be changed live in the sidebar.

## 13. Known limitations
- The default threshold `0.30` is a reasonable starting point for MiniLM but **has not been tuned on real model output**. Use the Evaluation page's trade-off chart to choose a value for your dataset.
- Semantic search can miss questions phrased very differently from the records, and can retrieve plausible but wrong records for questions that are close to the dataset topics; the LLM guard catches most of these but is not perfect.
- The prompt keeps the model grounded but cannot mathematically guarantee it. Always check the sources panel.
- Each question is answered independently (follow-up questions such as "and for MBA?" do not use earlier turns).
- Answer quality depends on dataset quality. The sample dataset is fictional and small (78 records).
- Groq model ids and free-tier rate limits change over time.
- English only (MiniLM is English-focused).

## 14. Publishing to GitHub
```powershell
git init -b main
git add .
git status          # confirm .env is NOT listed
git commit -m "Initial commit: College RAG chatbot"
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
