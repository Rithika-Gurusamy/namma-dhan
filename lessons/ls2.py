import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

text = "The tiger was tired, so it didn't cross the road."

tokens = encoding.encode(text)

print("Token IDs:", tokens)
print("Number of tokens:", len(tokens))

print("Decoded tokens:")

for token_id in tokens:
    print(token_id, "->", encoding.decode([token_id]))