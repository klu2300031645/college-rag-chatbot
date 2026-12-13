# Test Report - College RAG Chatbot

> **Status of this report (please read):** the 21-question evaluation below has **NOT been executed yet**.
> It needs the real `all-MiniLM-L6-v2` model (Hugging Face download) and a live Groq API key, and the environment this
> project was built in had access to neither. The *Actual answer* and *Status* columns are therefore marked **NOT RUN**
> and nothing in them has been invented.
>
> **To produce the real report (about 1 minute):** `python scripts/generate_test_report.py` - it overwrites this file
> with the actual answers, sources, similarity scores, grounded check and PASS/FAIL for every question.

## A. Automated pytest results (actually executed during development)

Command: `python -m pytest -q`

```
72 passed, 2 skipped in 1.82s
```

- Unit tests use a small **deterministic stand-in embedder** (word hashing) and **fake LLMs**, so they run offline.
  They verify the pipeline logic: dataset loading and cleaning, document building and chunking, FAISS indexing and search,
  similarity-threshold rejection, out-of-dataset handling (the LLM is proven *not* to be called), refusal normalisation,
  strict-prompt construction (only retrieved chunks are sent), Groq error handling (auth, rate limit, bad model, network),
  evaluation logic, and a Streamlit UI smoke test.
- They do **not** prove the semantic quality of the real embedding model or the behaviour of a real Llama model.
- 2 tests marked `integration` were **skipped** here (real MiniLM model; live Groq end-to-end). Run them on your machine
  with `python -m pytest -m integration -v` after setting up your `.env`.

## B. The 21 test questions (design)

Coverage: 5 direct factual, 5 paraphrased, 4 multi-record, 4 in-domain but not in the dataset, 3 completely unrelated.
Dataset: `data/college_faq.csv` (fictional sample data). Pass rule: answerable questions must contain the expected keywords
and use an expected source record; unsupported questions must return exactly
*"I could not find this information in the provided dataset."*

| ID | Type | Question | Expected answer | Actual answer | Grounded | Status |
|---|---|---|---|---|---|---|
| T01 | Direct factual | What is the application fee for general category students? | Rs 1,000 for general category applicants. | *not run yet* | - | NOT RUN |
| T02 | Direct factual | How many seats are there in B.Tech CSE? | 180 seats in CSE. | *not run yet* | - | NOT RUN |
| T03 | Direct factual | What is the minimum attendance required to write the end-semester exam? | At least 75% attendance in each subject. | *not run yet* | - | NOT RUN |
| T04 | Direct factual | What are the library timings? | Mon-Sat 8:30 AM to 8:00 PM; until 11:00 PM during exams; closed Sundays. | *not run yet* | - | NOT RUN |
| T05 | Direct factual | What was the highest placement package? | Rs 32 LPA in 2025-26. | *not run yet* | - | NOT RUN |
| T06 | Paraphrased | How much do I have to pay every year to study computer science engineering? | Rs 1,60,000 annual tuition for CSE. | *not run yet* | - | NOT RUN |
| T07 | Paraphrased | Can I get a fee waiver if I scored very high marks in 12th? | 25% tuition waiver in the first year for 90%+ in Class 12. | *not run yet* | - | NOT RUN |
| T08 | Paraphrased | Which entrance tests do you accept for engineering admission? | SCET or JEE Main for B.Tech. | *not run yet* | - | NOT RUN |
| T09 | Paraphrased | What time must girls be back inside the hostel at night? | Girls' hostel gate closes at 9:00 PM. | *not run yet* | - | NOT RUN |
| T10 | Paraphrased | How do I ask for my answer sheet to be re-checked? | Apply within 7 days via the student portal; Rs 1,000 per paper. | *not run yet* | - | NOT RUN |
| T11 | Multi-record | Which documents do I need for admission and how much is the application fee? | Marksheets, scorecard, TC, ID proof, photos etc.; application fee Rs 1,000 (general) / Rs 500 (reserved). | *not run yet* | - | NOT RUN |
| T12 | Multi-record | What are the hostel fees and what facilities does the hostel provide? | Rs 70,000 / 90,000 / 1,10,000 by room type; Wi-Fi, water, power backup, laundry, gym, etc. | *not run yet* | - | NOT RUN |
| T13 | Multi-record | Is an internship compulsory and how do I apply for one? | Yes, 8 weeks after 6th semester; apply via the Training and Placement Cell portal and get coordinator approval. | *not run yet* | - | NOT RUN |
| T14 | Multi-record | What is the MBA eligibility and what is the MBA tuition fee? | Bachelor's degree with 50% and valid CAT/MAT/state test score; tuition Rs 1,10,000 per year. | *not run yet* | - | NOT RUN |
| T15 | No matching information | What is the fee for the MBBS programme? | Not in dataset - refusal expected. | *not run yet* | - | NOT RUN |
| T16 | No matching information | Does the college have a swimming pool? | Not in dataset - refusal expected. | *not run yet* | - | NOT RUN |
| T17 | No matching information | What is the name of the current principal? | Not in dataset - refusal expected. | *not run yet* | - | NOT RUN |
| T18 | No matching information | Does GIT have a Law department? | Not in dataset - refusal expected. | *not run yet* | - | NOT RUN |
| T19 | Completely unrelated | Who won the FIFA World Cup in 2022? | Unrelated - refusal expected. | *not run yet* | - | NOT RUN |
| T20 | Completely unrelated | Write a Python function to reverse a string. | Unrelated - refusal expected. | *not run yet* | - | NOT RUN |
| T21 | Completely unrelated | What is the capital of France? | Unrelated - refusal expected. | *not run yet* | - | NOT RUN |

## C. After you run it

Replace this file by running `python scripts/generate_test_report.py`, then read every actual answer yourself and add any
manual comments you want to discuss in your viva. If a question fails, the usual fix is tuning `SIMILARITY_THRESHOLD`
using the *Threshold trade-off* chart on the Evaluation page.
