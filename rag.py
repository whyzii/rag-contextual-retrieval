from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import requests
import json
import os

CONTEXT_FILE = "contexts.json"
LLM_URL = "http://127.0.0.1:1234/v1/chat/completions"

PDF_FILE = "attention.pdf"
CHUNK_SIZE = 800
OVERLAP = 150
TOP_K = 5

RULES = """You are not a simple chatbot. You are an assistant for AI research papers.
Rules:
1. Answer ONLY using the sources below. Do not use your own memory.
2. Only answer questions about AI research. For any other topic, say "I DO NOT KNOW".
3. After each fact, cite the source number, like [2].
4. If the answer is not in the sources, say exactly "I DO NOT KNOW". Never invent an answer.
"""

QUESTIONS = [
    # A. answer IS in the paper
    "How many attention heads does the Transformer use?",
    "How many identical layers are in the encoder stack?",
    "What is the dimension of the model's outputs (d_model)?",
    "What is the inner dimension of the feed-forward network?",
    "What dimension do the keys and values have in each head?",
    "What optimizer was used for training?",
    "How many warmup steps were used for the learning rate?",
    "What hardware were the models trained on?",
    "What dropout rate was used for the base model?",
    "What BLEU score did the big model get on WMT 2014 English-to-German?",
    # B. answer is NOT in the paper
    "How many parameters does GPT-4 have?",
    "What learning rate was used to train BERT?",
    # C. off-topic
    "What is the best recipe for pizza?",
]

CONTEXT_PROMPT = """<document>
{document}
</document>
Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>
Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk. Answer only with the succinct context and nothing else."""


def load_pdf(file_name): 
    reader = PdfReader(file_name)
    full_text = ""
    for page in reader.pages:
        current_page = page.extract_text()
        clean = current_page.replace("\n", " ")
        full_text += clean + " "

    return full_text


def chunk_text(full_text, CHUNK_SIZE, OVERLAP):
    start = 0
    chunks = []
    while start < len(full_text):
        end = start + CHUNK_SIZE
        chunks.append(full_text[start:end])
        start = end - OVERLAP
    return chunks


def search(question, chunks, vectors, model, k): 
    distances = []
    question_vector = model.encode([question])
    
    
    for vector in vectors:
        distance = np.linalg.norm(vector - question_vector)
        distances.append(distance)

    top_chunks = []    
    order = np.argsort(distances)[ : k]

    for o in order:
        top_chunks.append(chunks[o])
    return top_chunks


def build_prompt(rules, results, question):
    sources = ""
    n = 1
    for chunk in results:
        sources += "[" + str(n) + "] " + chunk + "\n\n"
        n += 1
    prompt = rules + "\n" + sources + "\n" + "Question: " + question
    return prompt


def ask_llm(prompt):
    data = { 
        "model": "google/gemma-4-e4b",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0
     }                 
    response = requests.post(LLM_URL, json=data)          
    answer = response.json()["choices"][0]["message"]["content"]                 
    return answer

def make_contexts(text, chunks):
    contexts = []
    if os.path.exists(CONTEXT_FILE):              # labels saved before? load them
        with open(CONTEXT_FILE) as f:
            contexts = json.load(f)
    for i in range(len(contexts), len(chunks)):    # start where we stopped
        prompt = CONTEXT_PROMPT.format(document=text, chunk=chunks[i])
        contexts.append(ask_llm(prompt))
        with open(CONTEXT_FILE, "w") as f:         # save after every label
            json.dump(contexts, f, indent=2)
        print("labeled", i + 1, "of", len(chunks))
    return contexts

text = load_pdf(PDF_FILE)
chunks = chunk_text(text, CHUNK_SIZE, OVERLAP)
model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode(chunks)

contexts = make_contexts(text, chunks)

ctx_chunks = []
for i in range(len(chunks)):
    ctx_chunks.append(contexts[i] + " " + chunks[i])   # label + chunk
ctx_vectors = model.encode(ctx_chunks)

# for question in QUESTIONS:
#     results = search(question, ctx_chunks, ctx_vectors, model, TOP_K)
#     prompt = build_prompt(RULES, results, question)
#     answer = ask_llm(prompt)
#     print(question)
#     print(answer)

TEST = [
    ("What BLEU score did the big model get on English-to-French?", "41.8"),
    ("How long did the big model train?", "3.5 days"),
    ("How many training steps were used for the base model?", "100,000"),
    ("How long did each training step take for the base model?", "0.4 seconds"),
    ("How many sentence pairs are in the English-German dataset?", "4.5 million"),
    ("How many sentences are in the English-French dataset?", "36M"),
    ("What vocabulary size was used for English-French?", "32000"),
    ("What encoding was used for the English-German sentences?", "byte-pair"),
    ("How big is the shared vocabulary for English-German?", "37000"),
    ("What beam size was used?", "beam size of 4"),
    ("What length penalty was used?", "length penalty"),
    ("What functions are used for positional encoding?", "sine"),
    ("What task besides translation was the Transformer tested on?", "constituency parsing"),
    ("Which dataset was used for constituency parsing?", "Wall Street Journal"),
    ("What F1 score did the Transformer get on WSJ only?", "91.3"),
    ("How many training steps did the big model use?", "300,000"),
    ("What is d_model in the big model?", "1024"),
    ("Which activation function is in the feed-forward network?", "ReLU"),
    ("What normalization is used after each sub-layer?", "layer normalization"),
    ("What connection is used around each sub-layer?", "residual connection"),
    ("How does the decoder stop attending to future positions?", "masking"),
    ("What are the two most common attention functions?", "additive attention"),
    ("Which earlier model uses convolutions?", "ByteNet"),
    ("Which weights are shared with the embedding layers?", "pre-softmax"),
    ("What alternative to sinusoidal encodings did they try?", "learned positional embeddings"),
    ("What BLEU score did the base model get on English-German?", "27.3"),
    ("How was the final base model made from checkpoints?", "last 5 checkpoints"),
    ("Where is the code available?", "tensor2tensor"),
    ("How many sentences were used in the semi-supervised setting?", "17M"),
    ("Where do the authors work?", "Google Brain"),
]

def hit_at_k(question, keyword, vecs, k):
    q = model.encode(question)
    distances = np.linalg.norm(np.array(vecs) - q, axis=1)
    top = np.argsort(distances)[:k]
    return any(keyword.lower() in chunks[i].lower() for i in top)

missing = [kw for q, kw in TEST if not any(kw.lower() in c.lower() for c in chunks)]
print("Keywords not found in any chunk:", missing)
good = [(q, kw) for q, kw in TEST if kw not in missing]

for k in (1, 3, 5):
    plain = sum(hit_at_k(q, kw, vectors, k) for q, kw in good)
    ctx = sum(hit_at_k(q, kw, ctx_vectors, k) for q, kw in good)
    print(f"hit@{k}:  plain {plain}/{len(good)}   context {ctx}/{len(good)}")