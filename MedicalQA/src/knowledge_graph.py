from collections import defaultdict

import json
import spacy
from src.data_preprocess import *
class KnowledgeGraph:
    def __init__(self):
        self.graph = defaultdict(list)
    def add_edge(self, node1, node2):
        self.graph[node1].append(node2)
        self.graph[node2].append(node1)

    def get_neighbors(self, node):
        return self.graph[node]

nlp = spacy.load("en_core_web_sm")

def extract_entities_and_relations(text):
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    relations = []  # 这里可以添加关系提取的逻辑
    return entities, relations

def build_knowledge_graph(texts):
    kg = KnowledgeGraph()
    for text in texts:
        entities, relations = extract_entities_and_relations(text)
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                kg.add_edge(entities[i][0], entities[j][0])
        # 这里可以添加关系的处理逻辑
    return kg

def extract_entities_and_relations(text):
    doc = nlp(text)
    entities = [ent.text.strip() for ent in doc.ents]

    relations = []
    for sent in doc.sents:
        for e1 in entities:
            for e2 in entities:
                if e1!=e2 and f"{e1}治疗{e2}" in sent.text:
                    relations.append((e1, "治疗", e2))
    return entities, relations

def knowledge_graph():
    corpus=[]
    text = extract_text_from_pdf('dataset/knowledge-base/CCTPA.pdf')
    corpus.append(text)
    text = extract_text_from_pdf('dataset/knowledge-base/NCCN.pdf')
    corpus.append(text)
    text = extract_text_from_excel('dataset/knowledge-base/keywords.xlsx')
    corpus.append(text)
    text = extract_text_from_image('dataset/knowledge-base/TAC.jpg')
    corpus.append(text)

    with open('dataset/knowledge-base/corpus.txt','w',encoding='utf-8') as f:
        for text in corpus:
            f.write(text+'\n')

    kg = build_knowledge_graph(corpus)

    with open('dataset/knowledge-base/kg.json','w',encoding='utf-8') as f:
        json.dump(dict(kg.graph), f, ensure_ascii=False, indent=4)