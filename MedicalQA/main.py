import os
import sys
import argparse
from src.rag_system import RAGSystem
from src.data_preprocess import preprocess_data
from src.knowledge_graph import knowledge_graph
from src.model_training import train_model
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    parser = argparse.ArgumentParser(description="RAG System for Colorectal Cancer Knowledge")
    parser.add_argument("--question", type=str, required=True, help="Question to ask the system")
    args = parser.parse_args()
    preprocess_data('/dataset/medicla-Q&A/COADQA.xlsx')
    knowledge_graph()
    rag = RAGSystem('models/Qwen3-0.6B', 'dataset/knowledge-base/kg.json')
    train_model('dataset/medical-QA/qa_database.json')
    retrieved_docs = rag.retrieve(args.question)
    answer = rag.generate(args.question, retrieved_docs)
    print(answer)


if __name__ == "__main__":
    main()
