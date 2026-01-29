import torch


# load data

with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()


# unique charecters

chars = sorted(list(set(text)))
vocab_size = len(chars)

print(f"Vocab size: {vocab_size}")


# Mappings

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

