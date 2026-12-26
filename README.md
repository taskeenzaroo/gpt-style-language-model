# GPT: Building a GPT-Style Transformer from Scratch

GPT is a lightweight, educational implementation of a GPT-style decoder-only Transformer built using Python and PyTorch. The project explores the fundamental components behind autoregressive language models, from Byte Pair Encoding (BPE) tokenization to next-token prediction and text generation.

The implementation is designed to make the internal workings of GPT-style architectures easier to understand without relying on pre-trained models or high-level Transformer libraries.

## Project Overview

This project implements the core components of a decoder-only Transformer:

- Custom Byte Pair Encoding (BPE) tokenizer
- Token and positional embeddings
- Scaled dot-product attention
- Causal multi-head self-attention
- Padding and causal masking
- Feed-forward neural networks
- Residual connections
- Layer normalization
- Decoder block
- Next-token prediction
- Cross-entropy loss
- Model training using AdamW
- Autoregressive text generation

All core Transformer components are implemented directly using PyTorch tensor operations and neural network modules.

## Model Architecture

The model follows a decoder-only Transformer architecture.

```text
             Input Text
                  │
             BPE Tokenizer
                  │
              Token IDs
                  │
        Token + Positional Embeddings
                  │
          ┌───────────────────┐
          │ Layer Normalization
          │          │
          │ Multi-Head Causal
          │ Self-Attention
          │          │
          │ Residual Connection
          │          │
          │ Layer Normalization
          │          │
          │ Feed-Forward Network
          │          │
          │ Residual Connection
          └───────────────────┘
                  │
          Layer Normalization
                  │
             Linear Layer
                  │
                 Logits
                  │
           Next-Token Prediction
```

The decoder block uses pre-layer normalization and residual connections to improve training stability and gradient flow.

## 1. Byte Pair Encoding (BPE)

A custom BPE tokenizer is implemented to convert raw text into tokens.

The tokenizer:

1. Splits words into individual characters.
2. Counts adjacent token pairs.
3. Identifies the most frequent pair.
4. Merges that pair.
5. Repeats the process for a specified number of iterations.
6. Applies the learned merge rules to new text.

Example:

```text
Input: lowest

Possible tokenization:
['lowes', 't']
```

The tokenizer also supports encoding complete sentences while preserving spaces and punctuation.

## 2. Token and Positional Embeddings

Each token ID is converted into a dense vector using a learnable embedding layer.

Since self-attention alone does not encode token order, learnable positional embeddings are added to token embeddings.

```python
x = token_embeddings + positional_embeddings
```

## 3. Causal Multi-Head Self-Attention

The model implements scaled dot-product self-attention using Query, Key, and Value projections.

The attention scores are calculated as:

```text
Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V
```

A causal mask prevents each token from attending to future tokens, ensuring that predictions depend only on the current and previous tokens.

Multiple attention heads allow the model to learn different contextual relationships simultaneously.

Padding masks prevent the model from attending to padding tokens.

## 4. Feed-Forward Network

Each decoder block contains a position-wise feed-forward neural network.

```text
Embedding Dimension
        ↓
4 × Embedding Dimension
        ↓
       ReLU
        ↓
Embedding Dimension
```

## 5. Decoder Block

The decoder block combines:

- Pre-layer normalization
- Causal multi-head self-attention
- Residual connections
- Feed-forward neural network

These components form the core processing unit of the GPT-style architecture.

## 6. Next-Token Prediction

The model is trained using the autoregressive language modeling objective.

Given a sequence of tokens, the model predicts the next token at every position.

```text
Input:  A B C D
Target: B C D E
```

The model produces logits over the vocabulary, and cross-entropy loss is calculated between the predicted logits and the actual target token IDs.

Padding tokens are excluded from the loss calculation.

## Model Configuration

| Parameter | Value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Transformer blocks | 1 |
| Attention heads | 2 |
| Embedding dimension | 8 |
| Head dimension | 4 |
| Feed-forward dimension | 32 |
| Vocabulary size | 26 |
| Maximum sequence length | 35 |
| Trainable parameters | 1,610 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Training epochs | 500 |
| Loss function | Cross-entropy |

## Training Dataset

The initial prototype is trained on a small custom corpus:

```text
I love machine learning.
I love deep learning.
Machine learning is interesting.
Deep learning uses neural networks.
```

The corpus is tokenized, converted into numerical IDs, padded to a fixed length, and passed to the model for next-token prediction.

The small dataset is intentionally used to verify the architecture, training pipeline, and autoregressive generation mechanism.

## Training Results

The model was trained for 500 epochs using AdamW.

| Epoch | Training loss |
|---:|---:|
| 0 | 3.3488 |
| 50 | 2.8424 |
| 100 | 2.4471 |
| 150 | 2.0528 |
| 200 | 1.6266 |
| 250 | 1.2018 |
| 300 | 0.8355 |
| 350 | 0.5850 |
| 400 | 0.4226 |
| 450 | 0.3134 |

The decreasing training loss demonstrates that the model learns patterns in the training corpus.

These are training results only; generalization to unseen data has not been evaluated.

## Text Generation

Text is generated autoregressively.

The model:

1. Encodes the input prompt into token IDs.
2. Performs a forward pass.
3. Extracts the logits for the final token position.
4. Selects the token with the highest predicted probability.
5. Appends the predicted token to the input sequence.
6. Repeats the process.

The current implementation uses greedy decoding.

### Example

**Prompt:**

```text
I love
```

**Generated continuation:**

```text
I love machine learning.
```

**Prompt:**

```text
Deep learning
```

**Generated continuation:**

```text
Deep learning uses neural networks.
```

These examples demonstrate learned training-corpus patterns. Because the dataset is very small, generating additional tokens beyond the learned sentences may produce incoherent text.

## Technologies Used

- Python
- PyTorch
- Jupyter Notebook
- Regular Expressions
- Python Collections


## Key Learning Outcomes
Through this project, I explored:

- How BPE tokenization works.
- How text is represented numerically for neural networks.
- Why positional embeddings are necessary.
- How Query, Key, and Value projections work.
- How causal masking prevents future-token information leakage.
- How multi-head attention processes contextual relationships.
- How residual connections and layer normalization support training.
- How autoregressive language models are optimized.
- How next-token prediction enables text generation.

## Current Limitations
- The model is trained on only four sentences.
- The architecture contains a single decoder block.
- Text generation uses greedy decoding.
- No validation dataset has been used.
- The model is primarily a proof of concept rather than a general-purpose language model.
This GPT implementation demonstrates the fundamental mechanics of a GPT-style language model, from raw text processing and tokenization to Transformer-based sequence modeling and autoregressive text generation.

The project focuses on understanding and implementing the underlying architecture rather than relying on pre-trained models or high-level Transformer frameworks.
