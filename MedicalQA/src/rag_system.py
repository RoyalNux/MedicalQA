from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import faiss
import json


def text_to_vector(corpus_path, embeddings_path):
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

    with open(corpus_path, 'r', encoding='utf-8') as f:
        corpus = [line.strip() for line in f.readlines()]

    embeddings = model.encode(corpus, convert_to_tensor=True)
    torch.save(embeddings, embeddings_path)

def create_faiss_index(embeddings_path, index_path):
    embeddings = torch.load(embeddings_path).numpy()
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, index_path)


class RAGSystem:
    def __init__(self, model_path, knowledge_graph_path, index_path, embeddings_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        self.kg = self.load_knowledge_graph(knowledge_graph_path)
        self.embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.index = faiss.read_index(index_path)
        self.corpus_embeddings = torch.load(embeddings_path).numpy()

    def load_knowledge_graph(self, kg_path):
        with open(kg_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def retrieve(self, question):
        question_embedding = self.embedder.encode(question, convert_to_tensor=True).numpy()
        D, I = self.index.search(question_embedding, k=5)
        return I[0]

    def generate(self, question, retrieved_docs):
        context = ' '.join([self.corpus_embeddings[i] for i in retrieved_docs])
        input_text = f"question: {question} context: {context}"
        inputs = self.tokenizer(input_text, return_tensors="pt")
        outputs = self.model.generate(**inputs)
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer