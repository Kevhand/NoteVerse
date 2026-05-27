from sentence_transformers import SentenceTransformer
from torch.nn.functional import cosine_similarity
from transformers import AutoTokenizer
from transformers import AutoModelForSeq2SeqLM
import torch
from pypdf import PdfReader
import nltk
from nltk.tokenize import sent_tokenize
import numpy as np
import re
import faiss
from collections import Counter
from .models import Chunk, Document
import os


embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-T5-large")
model.to(device)

tokenizer = AutoTokenizer.from_pretrained("google/flan-T5-large")


summarize_model = AutoModelForSeq2SeqLM.from_pretrained(
    "facebook/bart-large-cnn"
)

tokenizer_summarize = AutoTokenizer.from_pretrained(
    "facebook/bart-large-cnn"
)


useless_keywords = [
    "certificate",
    "declaration",
    "supervisor",
    "head of department",
    "principal",
    "submitted in partial fulfillment"
]

def is_heading(line):
    line = line.strip()

    if re.match(r'^\d+\.', line):
        return True
    
    if len(line.split()) <= 6 and line.istitle():
        return True
    
    return False


def get_pdf_text(file_path):
    reader = PdfReader(file_path)
    text = ""
    for pages in reader.pages:
        text += pages.extract_text() 

    all_lines = []

    lines = text.split("\n")
    all_lines.extend(lines)

    lines_count = Counter(all_lines)

    clean_lines = []

    clean_text = ""
    for lines in all_lines:
        lines = lines.strip()

        if not lines:
            continue

        if lines_count[lines] > 3:
            continue
        clean_lines.append(lines)
    clean_text = "\n".join(clean_lines)

    return clean_text

def create_chunks(clean_text):

    sentences = sent_tokenize(clean_text)

    clean_sentences = []
    
    current_heading = []
    for sentence in sentences:

        if is_heading(sentence):
            current_heading = sentence
        
        if len(sentence.split()) < 5:
            continue
        sentence_lower = sentence.lower()

        if any(keyword in sentence_lower for keyword in useless_keywords):
            continue
        
        clean_sentences.append(sentence)

    def count_tokens(text):
        return len(
            tokenizer.encode(text, truncation = False)
        )

    current_chunk = ""

    max_tokens = 400

    overlap_sentences = 2

    chunks = []

    for sentence in clean_sentences:
        temp_chunk = current_chunk + sentence + " "

        if count_tokens(temp_chunk) < max_tokens:
            current_chunk = temp_chunk

        else:
            chunks.append({
                "heading": current_heading,
                "chunk_text": current_chunk
            }) 
            last_sentences = sent_tokenize(current_chunk)[-overlap_sentences:]
            current_chunk = " ".join(last_sentences) + " " + sentence + " "

    if current_chunk:
        chunks.append({
            "heading": current_heading,
            "chunk_text": current_chunk
        })
    return chunks
        

def create_embeddings(chunks, document):
    chunk_texts = [
        chunk["chunk_text"]
        for chunk in chunks
    ] 

    embeddings = embeddings_model.encode(
        chunk_texts,
        convert_to_tensor = True,
        device = device
    )

    chunked_data = []

    for i, chunk in enumerate(chunks):
        chunked_data.append({
            "id": i,
            "heading": chunk["heading"],
            "chunk_text": chunk["chunk_text"]
        })

    index = faiss.IndexFlatIP(embeddings.shape[1])

    embeddings_np = embeddings.cpu().numpy().astype("float32")
    
    faiss.normalize_L2(embeddings_np)
    
    index.add(embeddings_np)

    os.makedirs("indices", exist_ok=True)
    
    faiss.write_index(
        index,
        f"indices/doc_{document.id}.index"
    )
    return chunked_data


def retrieve_context(query, document):
    index = faiss.read_index(
        f"indices/doc_{document.id}.index"
    )

    chunks = Chunk.objects.filter(document = document).order_by("chunk_id")
    
    query_embeddings = embeddings_model.encode([query], convert_to_tensor=True, device = device)

    query_embeddings_np = query_embeddings.cpu().numpy().astype("float32")

    faiss.normalize_L2(query_embeddings_np)

    distance, indices = index.search(query_embeddings_np, k=3)

    retrieved_chunks = []
    for i in indices[0]:
        retrieved_chunks.append(
            chunks[int(i)]
        )

    return retrieved_chunks



def get_context(retrieved_chunks):
    contexts = []
    for chunk in retrieved_chunks:
        contexts.append(
            f"""
            [section: {chunk.heading}]
            {chunk.chunk_text}
            """
        )
    final_context = "\n\n".join(contexts)

    return final_context


def summarize_chat(prev_response):

    prompt = f"""
    Summarize the following conversation briefly.

    Focus on:
    - key topics discussed
    - important technical details
    - conclusions

    Conversation:
    {prev_response}

    Summary:
    """

    input_ids = tokenizer_summarize(
        prompt,
        truncation = True,
        return_tensors = "pt",
        max_length = 512
    )

    input_ids = {k: v.to(device) for k, v in input_ids.items()}


    summary_ids = summarize_model.generate(
        **input_ids,
        max_new_tokens = 50,
        num_beams = 4,
        early_stopping = True
    )


    summarized_chat = tokenizer_summarize.decode(
        summary_ids[0],
        skip_special_tokens = True
    ) 

    return summarized_chat


def upload_get_response(context, query, prev_response_summary):

    prompt = f"""
        You are an expert AI research assistant.

        Your task is to provide a detailed, well-structured explanation using ONLY the provided context. The explanation should be minimum 4-5 sentences long.

        Requirements:
        - Explain concepts clearly
        - Include important technical details
        - Write at least 5-8 sentences
        - If the context contains workflow or architecture details, explain them step-by-step
        - Do not give short answers

        summary: {prev_response_summary}

        context: {context}
        
        question: {query}

        Detailed Answer:
    """

    input_ids = tokenizer(
        prompt,
        return_tensors = "pt",
    ).to(device)

    outputs = model.generate(
        **input_ids,
        max_new_tokens = 300,
        do_sample = False,
        repetition_penalty = 1.2,
        no_repeat_ngram_size = 3
    )

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens = True
    )

    return response