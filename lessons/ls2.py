'''
import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

text = "The tiger was tired, so it didn't cross the road."

tokens = encoding.encode(text)

print("Token IDs:", tokens)
print("Number of tokens:", len(tokens))

print("Decoded tokens:")

for token_id in tokens:
    print(token_id, "->", encoding.decode([token_id]))

'''
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

words = [
    "Tiger",
    "Lion",
    "Car",
    "Road"
]

embeddings = model.encode(words)

for word, embedding in zip(words, embeddings):
    print(word)
    print("Dimensions:", len(embedding))
    print("Vector:", embedding[:5])
    print()
