from langchain_huggingface import HuggingFaceEmbeddings
from torch import embedding


embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')


text = "Who won IPL match?"

vector = embedding.embed_query(text)

print(str(vector))