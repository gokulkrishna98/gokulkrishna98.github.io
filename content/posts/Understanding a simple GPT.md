---
title: "Understanding a simple GPT"
date: 2026-12-29
draft: false
ShowToc: true
---

In this blog, I note my understanding of how a simple Generative Pre-trained Transformer (GPT) works. It is a learning implementation of Karpathy's [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY). This will involve three parts:
1. How the GPT inferencing works treating it as black box ?
2. Model architecture.
3. How do we train it ?

Code for it can be found at : https://github.com/gokulkrishna98/shakespeare-gpt
## Problem

The goal is that we want to train a deep neural network, where we pass in text and it predicts the next text. 

## 1. How the GPT inferencing works treating it as black box ?

There are three main stages:
1. Tokenization.
2. Logits, probabilities and sampling.
3. Decode loop.
   
### Tokenization

Neural networks don't operate on text directly; they need numbers. So we first convert the text into the form the network expects. This process is called tokenization. A token is a number (long integer) which represents a basic unit which the text is made of (word, character or collection of characters) and the tokenizer converts the text into collection of tokens and vice versa.

Tokenizer has two functionality:
1. Encode: converts text to list of numbers.
2. Decode: converts list of numbers into text.

In our experiment, we will treat unit of text to be character and this makes our tokenizer simple. The vocabulary becomes all the characters in our text, each character is assigned a number from 0 to vocab size-1, encode converts char to this number and decode does the vice versa.

```python
chars = sorted(list(set(text)))
vocab_size = len(chars)  # 65
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]        # string -> list of ints
decode = lambda l: ''.join([itos[i] for i in l])  # list of ints -> string
```

Now the problem is simple, we have a list of tokens and ask the model what the next token is ?

### Logits, probabilities and sampling

Now, we have list of tokens given by the user. For simplicity, let us take batch size 1, that is only one user is giving us the list of tokens.

We pass the list of tokens as a tensor of shape (B, T) to the model, where B is the batch size (1 here) and T is the number of tokens. It emits a logit tensor of shape (B, T, vocab_size): one vector of vocab_size scores for *every* position, each being the model's prediction of the token that comes after that position. For generation we only care about the last position, since that is the prediction for the next, not-yet-seen token, so we take `logits[:, -1, :]`, which has vocab_size elements. Now, we get the probabilities by performing softmax operation over this logits.

softmax operation: Rescales them so that the elements of the n-dimensional output Tensor lie in the range [0, 1] and sum to 1.

$$
\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{n} e^{x_j}}
$$
After this, we get probabilities for all the tokens (There are vocab size tokens, so we get vocab size probabilities). Choosing what the next token from this collection of probabilities is called sampling. There are many different methodology, but we will just go over two of them:

1. Greedy: always pick the highest-probability token (`argmax`over logits). Deterministic, no randomness, temperature = 0. 
2. Unconstrained sampling: softmax the (temperature-scaled) logits over the full vocab, then draw one token via multinomial

> **Aside: Temperature**
>
> **Temperature** (\(T\)) is a scalar that reshapes the logits before softmax: \(p_i = \text{softmax}(x_i / T)\)
>
> | Temperature | Effect on distribution                                         | Output                    |
> | ----------- | -------------------------------------------------------------- | ------------------------- |
> | \(T = 0\)     | Degenerates to greedy / `argmax`: always picks the top token   | Fully deterministic       |
> | \(T < 1\)     | Sharpens it: high-probability tokens become even more dominant | More focused, predictable |
> | \(T = 1\)     | No change: the model's raw predicted distribution              | As trained                |
> | \(T > 1\)     | Flattens it: low-probability tokens get more of a chance       | More random, diverse      |
>
> *Dividing by a literal 0 produces `nan`, so real implementations special-case \(T = 0\) as `argmax`. The simple `generate` function below does not, so always pass a temperature > 0 to it.*

> **Aside: Multinomial sampling**
>
> **Multinomial** sampling means randomly drawing one outcome from a set of options, weighted by their probabilities. A token with probability 0.6 is picked about 60% of the time.

![](/images/gpt-inference.svg)
*One inference step: encode "hell", run the model, take the last row of logits, softmax, sample "o". Values are illustrative.*

### Decode Loop

We performed tokenization, passed it to the model, got the logits, calculated probabilities and then sampled the next token. This gives us just the _next single token_. To generate a full sequence — a sentence, a paragraph — we need to repeat this process, feeding each new token back in to predict the one after it. This repeated process is called **autoregressive decoding**

"Autoregressive" literally means "regressing on itself" - each output is a function of previous outputs. In language modeling, this means: **to predict token t, condition on all tokens 1 through t-1.**

$$
P(x_1, x_2, x_3, \dots, x_n) = P(x_1) \cdot P(x_2 \mid x_1) \cdot P(x_3 \mid x_1, x_2) \cdot \dots \cdot P(x_n \mid x_1, \dots, x_{n-1})
$$

Following this, we append the predicted token to the input token list, this new token list will be the input at time t and pass it to model, whose output will determine the token t+1.

Unfortunately, there is a limitation, we do not have infinite resources, our models cannot handle when t approaches large value, it cannot account for all the previous tokens. This introduces another term called **context window**.

A context window is the **maximum number of tokens the model can "see" and attend to at once.** It's a hard architectural limit, not a soft preference. In our simple implementation, we set this as 256 tokens (called `block_size` in the code), so our model sees the last 256 tokens to predict the next token.

![](/images/gpt-decode-loop.svg)
*Top: each step crops to the last `block_size` tokens, predicts one token and appends it. Bottom: with a toy `block_size` of 4, the window slides forward and the oldest tokens drop out of view.*

```python
def generate(idx, model, max_new_tokens, temperature=1.0):
    for _ in range(max_new_tokens):
        # context window: only look at the last block_size tokens
        idx_block_window = idx[:, -block_size:]

        # forward pass -> P(next_token | context)
        logits, _ = model.forward(idx_block_window)
        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)

        # sample next token
        idx_next = torch.multinomial(probs, num_samples=1)

        # autoregressive step: append prediction, feed back as input
        idx = torch.cat((idx, idx_next), dim=1)

    return idx
```

idx is the tensor of tokens with shape (B, T) (here (1, T)), model is the GPT model (the black box), and max_new_tokens tells us how many tokens to predict (the length of the loop).

## 2. Model Architecture:

The previous section explained how inference works, treating the model as a black box. Now let us understand what this black box that predicts the next token looks like.

**Whole Model**
![](/images/gpt-architecture.svg)
*The whole model: token and position embeddings are added, pass through 6 stacked transformer blocks, a final LayerNorm and the LM head, giving one row of 65 logits per position.*


The model architecture has following components:
1. Embedding table.
2. Transformer blocks.
	- Multi-head attention.
	- Mask
3. LM head.

**Embedding table**

Token ids (46, 43, 50, 50, …) are just labels: 46 being close to 43 means nothing. The embedding table is a lookup table with one row per token (65 rows of 384 numbers): token 46 simply picks row 46. These rows are learned during training, and the model works on these vectors instead.

A second table does the same for each position (0 to 255), so the model also knows the token order. The two vectors are added, as the figure below shows.

![](/images/gpt-embedding.svg)


> **Aside: Why 384?**
>
> 384 is `n_emb` in `gpt.py`, the **C** in `(B, T, C)`: the length of the vector that represents each token.
>
> - It is a hyperparameter you choose, not something the model learns.
> - Both tables must have the same width so a token row and a position row can be added.
> - 384 = 6 heads × 64: each attention head works on its own 64-number slice (`head_size = n_emb // n_head`).
> - Bigger means more room to encode meaning, but more parameters and compute. GPT-2 small uses 768 (= 12 × 64).
> - 384 is the setting from Karpathy's video: big enough for Shakespeare-like text, small enough to train on one GPU or a laptop.

**Transformer Block**

A block maps \(x\) of shape (B, T, 384) to the same shape, with a residual connection around each part:

$$
\begin{aligned}
x &\leftarrow x + \text{MHA}(\text{LN}_1(x)) \\
x &\leftarrow x + \text{FFN}(\text{LN}_2(x))
\end{aligned}
$$

**Multi-head attention** runs 6 heads in parallel, concatenates them and mixes them with \(W^O\) (384 × 384):

$$
\text{MHA}(x) = \text{Dropout}\big(\text{Concat}(\text{head}_1, \dots, \text{head}_6)\, W^O\big)
$$

**One head**, with \(Q = xW_Q\), \(K = xW_K\), \(V = xW_V\) (each 384 × 64) and the causal mask \(M\) (\(0\) for earlier tokens, \(-\infty\) for future ones):

$$
\text{head}_i = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{64}} + M\right) V
$$

**The causal mask** \(M\) lets token \(i\) attend only to tokens \(j \le i\). For "hell" (T = 4):

$$
M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
\qquad
M = \begin{bmatrix}
0 & -\infty & -\infty & -\infty \\
0 & 0 & -\infty & -\infty \\
0 & 0 & 0 & -\infty \\
0 & 0 & 0 & 0
\end{bmatrix}
$$

Since \(e^{-\infty} = 0\), the softmax gives future tokens zero weight. This matters in training: the model predicts the next token at every position at once, and without the mask each position could simply look at the answer. In `gpt.py` this is `torch.tril` plus `masked_fill(..., float('-inf'))`.

**Feed-forward**, applied to each token on its own (\(W_1\): 384 × 1536, \(W_2\): 1536 × 384):

$$
\text{FFN}(x) = \text{Dropout}\big(\text{ReLU}(xW_1 + b_1)\, W_2 + b_2\big)
$$

![](/images/gpt-transformer-block.svg)

I won't be explaining the architecture, as each component is rich with nuances and research papers associated with it. It is beyond the scope of this article.

## 3. How do we train it ?

You can find the training script in the repo, but there were three main steps for this:
1. Dataset
2. Weight initialization
3. Loss function

### Dataset

The whole text (about 1.1M characters) is encoded to token ids and split: the first 90% for training, the last 10% for validation.

From the training part we cut a chunk `x` at a random spot; the target `y` is the same chunk shifted by one. Each training step uses a batch of 64 such chunks, each 256 tokens long, so `x` and `y` are `(64, 256)`.

![](/images/gpt-dataset.svg)

### Weight initialization

All weights start as small random numbers and all biases at zero:

$$
W \sim \mathcal{N}(0,\ 0.02^2), \qquad b = 0
$$

- **Random, not zero:** if all weights were equal, every neuron would get the same gradient and stay identical. Random values let each one learn something different (breaking symmetry).
- **Why 0.02:** small weights keep the first predictions close to uniform over the 65 characters, so training starts calm instead of confidently wrong. The value itself is a GPT-2 convention that works well in practice.
- **Bias 0:** the random weights already break symmetry, so biases need no head start; the model learns them.

### Loss function

The loss is cross-entropy: the negative log of the probability the model gave the correct next token, averaged over every position in the batch:

$$
\mathcal{L} = -\frac{1}{B\,T} \sum_{b=1}^{B} \sum_{t=1}^{T} \log \text{softmax}\big(\text{logits}_{b,t}\big)_{y_{b,t}}
$$

![](/images/gpt-loss.svg)

Training (AdamW) lowers \(\mathcal{L}\), which pushes up the probability of the right character. A quick sanity check: an untrained model guesses uniformly, so its loss should start near \(-\ln(1/65) \approx 4.17\).
