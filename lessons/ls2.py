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


''' 
note : positional encoding 

- positional information abt the tokens , letsay yu have the sentences 'the tiger bites the man'
'the man bites the tiger' so here both the senteces have the same words so yu would almost have the same tokens too , but the issue here is that both the sentences differ in meaning 
therefore if the postion/sequence in which the tokens are processed by the model matters 
therefore the transformer architecture has its internal part that is responsible for like generating the positional sequence/info for the tokens that come from the embedding layer 
like A TOKEN -> vector + positional info 
lets say a token -> vector -> [9 , 8.5, 5 , 6]
then the position -> [1,2,3,4]
then the TOKEN and its embedding = [10,10.5,5,6]
