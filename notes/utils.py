from sentence_transformers import SentenceTransformer
from torch.nn.functional import cosine_similarity
from transformers import AutoTokenizer
from transformers import AutoModelForSeq2SeqLM
import torch
from pypdf import PdfReader
import nltk
from nltk.tokenize import sent_tokenize


#Loading of sentence transformer and generation models 
embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-T5-large")
model.to(device)

tokenizer = AutoTokenizer.from_pretrained("google/flan-T5-large")


def get_pdf_text(file_path):
    reader = PdfReader(file_path)
    text = ""
    for pages in reader.pages:
        text += pages.extract_text() 
    return text


def upload_get_response(text, query):
    sentences = sent_tokenize(text)

    def count_tokens(text):
        return len(
            tokenizer.encode(text, truncation = False)
        )

    current_chunk = ""

    max_tokens = 400

    overlap_sentences = 2

    chunks = []

    for sentence in sentences:
        temp_chunk = current_chunk + sentence + " "

    if count_tokens(temp_chunk) < max_tokens:
        current_chunk = temp_chunk

    else:
        chunks.append(current_chunk) 
        last_sentences = sent_tokenize(current_chunk)[-overlap_sentences:]
        current_chunk = " ".join(last_sentences) + " " + sentence + " "

    if current_chunk:
        chunks.append(current_chunk)

    while True:
        query = input("Ask your question: ")

        if query.lower() == "exit":
            break

        embeddings = embeddings_model.encode(
            chunks,
            convert_to_tensor = True,
            device = device
        )


        query_embeddings = embeddings_model.encode([query], convert_to_tensor = True, device=device)

        similarity = cosine_similarity(query_embeddings, embeddings)

        print(similarity)

        k = min(4, similarity.shape[0])

        top_similar_chunk = torch.topk(similarity, k=k)

        chunk_index = top_similar_chunk.indices

        contexts = []
        for index in chunk_index:
            contexts.append(chunks[index.item()])


        context = "\n".join(contexts)



        prompt = f"""
            You are an expert AI research assistant.

            Your task is to provide a detailed, well-structured explanation using ONLY the provided context. The explanation should be minimum 4-5 sentences long.

            Requirements:
            - Explain concepts clearly
            - Include important technical details
            - Write at least 5-8 sentences
            - If the context contains workflow or architecture details, explain them step-by-step
            - Do not give short answers


            context: {context}
            
            question: {query}

            Detailed Answer:
        """

        input_ids = tokenizer(
            prompt,
            return_tensors = "pt"
        ).to(device)
        print(prompt)

        outputs = model.generate(
            **input_ids,
            max_new_tokens = 300,
            do_sample = False,
            temperature = 0.3,
            top_k = 50,
            top_p = 0.95,
            repetition_penalty = 1.2,
            no_repeat_ngram_size = 3
        )

        response = tokenizer.decode(
            outputs[0],
            skip_special_tokens = True
        )

        return response