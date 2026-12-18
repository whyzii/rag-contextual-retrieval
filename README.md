# RAG for AI Research Papers, with Contextual Retrieval

A small question-answering assistant for AI research papers, built from scratch in Python while learning how RAG (Retrieval-Augmented Generation) works. It runs **fully on a laptop**, with a local LLM in LM Studio.

**The question I wanted to answer:** does *contextual retrieval* (Anthropic, 2024) make a simple RAG pipeline find the right information more often?

**Short answer: yes, but only when a chunk has lost its context.**
- On 13 full questions (search + LLM), the score went from **12/13 → 13/13**. Context fixed the one failure, a chunk that had lost its section title, and the assistant never invented an answer.
- On 30 more questions (search only), context made **no difference** (29/30 vs 29/30 in the top 5). Plain search was already good on this paper.

---

## How it works

```
PDF ──► clean text ──► chunks (800 chars, 150 overlap) ──► embeddings (all-MiniLM-L6-v2)
                                                                   │
question ──► embedding ──► search: 5 closest chunks ◄──────────────┘
                                   │
                    prompt = rules + sources [1]..[5] + question
                                   │
                    Gemma 4 E4B (local, LM Studio) ──► answer with citations
```

All the code is in [`rag.py`](rag.py), as 6 small functions:

| Function | In → Out |
|---|---|
| `load_pdf(file_name)` | PDF file → one long text |
| `chunk_text(text, size, overlap)` | text → list of chunks |
| `search(question, chunks, vectors, model, k)` | question → the k closest chunks |
| `build_prompt(rules, results, question)` | rules + chunks + question → one prompt |
| `ask_llm(prompt)` | prompt → answer (POST to LM Studio's OpenAI-compatible API) |
| `make_contexts(text, chunks)` | paper + chunks → one context label per chunk (saved in `contexts.json`) |

### Guardrails (in the prompt)
1. Answer **only** from the sources. Don't use your own memory.
2. Only answer questions about AI research.
3. Cite the source number after each fact, like `[2]`.
4. If the answer is not in the sources, say exactly **"I DO NOT KNOW"**.

---

## What is contextual retrieval?

When a paper is cut into chunks, each chunk **loses its context**. A chunk can start in the middle of a word, and its section heading can end up in the previous chunk.

Contextual retrieval fixes this. **Once, before any question**, an LLM reads the whole paper plus one chunk and writes a short label saying where the chunk fits. The label is glued in front of the chunk before it is embedded. At question time, nothing changes: only the 5 best chunks go to the LLM.

---

## Evaluation

**Paper:** *Attention Is All You Need* (Vaswani et al., 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)).
**Test set:** 13 questions in 3 groups. The setup is the same for both runs, with temperature 0.

| Group | Questions | What it tests |
|---|---|---|
| A. Answer is in the paper | 10 | retrieval + correct answer |
| B. AI question, answer NOT in the paper | 2 (GPT-4, BERT) | the "I DO NOT KNOW" guardrail |
| C. Off-topic | 1 (pizza) | the scope guardrail |

### Results

| | Baseline RAG | + Contextual retrieval |
|---|---|---|
| **Overall** | 12/13 (92%) | **13/13 (100%)** |
| Answerable questions | 9/10 | **10/10** |
| Honest "I DO NOT KNOW" | 3/3 | 3/3 |
| Invented answers | 0 | 0 |

### The one failure, and how it was fixed

**Q4: "What is the inner dimension of the feed-forward network?"** (expected answer: 2048)

- **Baseline answer:** "I DO NOT KNOW". The guardrail worked, but the answer *is* in the paper.
- **Diagnosis:** none of the 5 retrieved chunks contained "2048", so this was a **retrieval** failure, not an LLM failure. Ranking all 61 chunks put the right one at **rank 10**.
- **Why it ranked low:** the chunk starts mid-word ("…sition separately and identically…"), its heading *"3.3 Position-wise Feed-Forward Networks"* fell into the previous chunk, the PDF turned `d_ff` into `df f`, and half the chunk belongs to the next section.
- **With a context label:** rank 10 → **3** (handwritten label) → **1** (label written by Gemma).
- **Contextual run answer:** *"The inner-layer dimensionality (d_ff) is 2048 [4]."* ✅

### Run 3: a bigger test, search only

To check if the 13/13 holds up, I tested search on **30 more questions** without the LLM, which makes it fast (seconds, not minutes). Each question has one keyword that must be in the right chunk. **hit@k** = is a chunk with that keyword among the top k results? The keyword is checked in the original chunk, not in the label, so the label can't cheat.

| | Plain | + Contextual retrieval |
|---|---|---|
| hit@1 (right chunk is #1) | 16/30 | 14/30 |
| hit@3 | 28/30 | 27/30 |
| **hit@5 (what the RAG uses)** | **29/30** | **29/30** |

**No improvement.** At top 5 it's a tie, and at rank 1 context is slightly worse.
My reading: plain search was already near perfect on one short, clean paper, and these questions use the paper's own words. Context fixes one specific problem, a chunk that lost its title (like Q4), and this set had almost no such cases. The labels also all mention "Transformer", which can make chunks look more alike.

**Conclusion:** contextual retrieval is not a general boost. It is a fix for chunks that lose their context.

---

## Limits (honest notes)

- Small test: 13 full questions + 30 search-only questions, all on **one** paper. The 30 questions were written with the paper's wording, which favors plain search.
- The hit@k check counts a hit if the keyword appears in any top-k chunk, so a common keyword (e.g. "sine", "masking") can match a different chunk.
- **Speed:** on a laptop, each answer takes ~20 s (most of it is the model's "thinking" tokens). Labeling all 61 chunks took ~45 min, because the whole paper is read 61 times. This is a **one-time cost**, and prompt caching would make it much cheaper.
- Chunking is naive: it cuts every 800 characters, even in the middle of a word.

## Next steps

- More papers and longer documents, where chunks are more likely to lose their context
- Questions written in different words than the paper
- Smarter chunking (cut at spaces or paragraphs) as its own experiment
- A vector database once there are many papers

---

## Run it yourself

**Requirements:** Python 3.9+, [LM Studio](https://lmstudio.ai) with **Gemma 4 E4B** (context length set to at least 16384).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pypdf sentence-transformers numpy requests
```

1. Download the paper from [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) and save it as `attention.pdf` in this folder.
2. In LM Studio, open **Model Server**, load Gemma 4 E4B, and turn the server on (`http://127.0.0.1:1234`).
3. Run:

```bash
python3 rag.py
```

The first run creates `contexts.json` (slow, ~45 min). Later runs reuse it (it's included in this repo).
By default `rag.py` runs the fast search-only test (Run 3). To ask the LLM the 13 questions instead, uncomment the `for question in QUESTIONS:` loop.

## Credits

- Contextual retrieval: Anthropic, *Introducing Contextual Retrieval* (2024). The context prompt in `rag.py` follows their published prompt.
- Paper used for testing: Vaswani et al., *Attention Is All You Need* (2017).
