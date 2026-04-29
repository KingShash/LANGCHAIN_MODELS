from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import openai
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

embedding = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"   # 384 dims, beats OpenAI ada on MTEB
)


documents = [
    
    "Sachin Tendulkar, widely known as the 'Master Blaster' or the 'God of Cricket,' is one of the most prolific batsmen in the history of the sport. Over a 24-year career, he became the first player to score 100 international centuries and remains the leading run-scorer in both Test and ODI cricket. He received India's highest civilian award, the Bharat Ratna, in 2014, becoming the first sportsperson to do so.",
    
    "Virat Kohli is celebrated as one of the greatest all-format batsmen and is the former captain of the Indian national team. He holds the record for the most centuries in ODI cricket and has earned over 900 rating points across all three formats, a feat unmatched by any other batter. Known for his aggressive leadership, he is also the most successful Test captain in Indian history with the most wins under his belt.",
    
    "Mahendra Singh Dhoni, often called 'Captain Cool,' is the only captain in cricket history to lead his team to victory in all three major ICC trophies: the T20 World Cup (2007), the ODI World Cup (2011), and the Champions Trophy (2013). A legendary wicketkeeper-batsman, he is also the only Indian player to achieve 100 ODI wins as a captain. His calm demeanor and finishing skills made him a foundational figure in modern Indian cricket.",
    
    "Kapil Dev is a legendary all-rounder who famously led India to its first-ever World Cup victory in 1983. He remains the only player in history to have combined more than 5,000 Test runs with over 400 wickets, highlighting his immense versatility as a fast-medium bowler and hard-hitting batsman. In 2002, he was honored by Wisden as the Indian Cricketer of the Century for his transformative impact on the game."
]

query = 'tell me about bumrah'

doc_embedding = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)


scores = cosine_similarity(np.array([query_embedding]), np.array(doc_embedding))[0]

index, score = sorted(list(enumerate(scores)),key=lambda x:x[1])[-1]


print(query)
print(documents[index])
print("Similarity score is:", score)


