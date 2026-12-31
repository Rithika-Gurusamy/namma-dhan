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

import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

words = [
    "Tiger",
    "Lion",
    "Car",
    "Road"
]

embeddings = model.encode(words)

d_model = embeddings.shape[1]
d_k = 64

np.random.seed(42)
W_q = np.random.randn(d_model, d_k)
W_k = np.random.randn(d_model, d_k)
W_v = np.random.randn(d_model, d_k)

Q = embeddings @ W_q
K_cache = embeddings @ W_k
V_cache = embeddings @ W_v

scores = (Q @ K_cache.T) / np.sqrt(d_k)
weights = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
attention_output = weights @ V_cache

print("Embeddings shape:", embeddings.shape)
print("K_cache shape:", K_cache.shape)
print("V_cache shape:", V_cache.shape)
print("Attention output shape:", attention_output.shape)
print("Attention weights:\n", np.round(weights, 3))

import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

words = ["Tiger", "Lion", "Car", "Road"]
embeddings = model.encode(words)

d_model = embeddings.shape[1]
d_k = 64

np.random.seed(42)
W_q = np.random.randn(d_model, d_k)
W_k = np.random.randn(d_model, d_k)
W_v = np.random.randn(d_model, d_k)

K_cache = embeddings @ W_k
V_cache = embeddings @ W_v

new_word = ["Forest"]
new_embedding = model.encode(new_word)

q_new = new_embedding @ W_q
k_new = new_embedding @ W_k
v_new = new_embedding @ W_v

K_cache = np.vstack([K_cache, k_new])
V_cache = np.vstack([V_cache, v_new])

scores = (q_new @ K_cache.T) / np.sqrt(d_k)
weights = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
new_attention_output = weights @ V_cache

print("Updated K_cache shape:", K_cache.shape)
print("Updated V_cache shape:", V_cache.shape)
print("New word attention weights:", np.round(weights, 3))
print("New attention output shape:", new_attention_output.shape)
