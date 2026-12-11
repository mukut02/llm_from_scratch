# Transformer Architectures: Encoder-Only, Decoder-Only, and Encoder-Decoder (Seq2Seq)

## 1. Introduction

Transformers use attention mechanisms to process sequences and model relationships between tokens. Depending on the task, they use one of three primary architectures:

1. **Encoder-only:** Understands and represents input sequences.
2. **Decoder-only:** Generates output sequences autoregressively.
3. **Encoder-Decoder (Seq2Seq):** Transforms an input sequence into a new output sequence.

---

## 2. Encoder Architecture

An encoder converts an input sequence into contextualized representations by capturing relationships across all tokens simultaneously.

**Example:** Given `I love machine learning`, the encoder processes the entire sentence at once to produce a context-aware vector for each token.

### Architecture and Working

1. **Tokenization:** Split the input into discrete tokens (`I`, `love`, `machine`, `learning`).
2. **Token Embeddings:** Map each token to a dense numerical vector. For batch size $B$, sequence length $T$, and embedding dimension $d_{\text{model}}$:
   $$X \in \mathbb{R}^{B \times T \times d_{\text{model}}}$$
3. **Positional Encoding:** Because self-attention is permutation-invariant, positional embeddings ($PE$) are added to preserve token order:
   $$X' = X + PE$$
4. **Multi-Head Self-Attention (MHA):** Uses bidirectional self-attention without causal masking, allowing every token to attend to both past and future tokens:
   $$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
5. **Add & Layer Normalization:** Stabilizes training via residual connections:
   $$X_1 = \text{LayerNorm}(X' + \text{MHA}(X'))$$
6. **Feed-Forward Network (FFN):** Applies a position-wise MLP followed by another residual connection and normalization:
   $$\text{FFN}(x) = W_2\sigma(W_1x + b_1) + b_2$$
   $$X_2 = \text{LayerNorm}(X_1 + \text{FFN}(X_1))$$

Stacking multiple encoder blocks yields the final contextualized representations:

$$H = [h_1, h_2, \ldots, h_T]$$

- **Applications:** Sentence classification, sentiment analysis, Named Entity Recognition (NER), extractive QA, semantic similarity.
- **Examples:** BERT, DistilBERT, ModernBERT, RoBERTa, ALBERT.

---

## 3. Decoder Architecture

A decoder generates an output sequence one token at a time by predicting the next token from previously generated tokens.

**Example:** Given `I love machine`, the decoder predicts `learning`.

### Architecture and Working

1. **Input Embeddings & Positional Encoding:** Converts previously generated tokens into vectors and adds positional information.
2. **Masked Multi-Head Self-Attention:** Applies a causal mask ($M$) so tokens can only attend to current and preceding positions. For `I love machine learning`:
   - Token 1 $\rightarrow$ Token 1
   - Token 2 $\rightarrow$ Tokens 1, 2
   - Token 3 $\rightarrow$ Tokens 1, 2, 3
   - Token 4 $\rightarrow$ Tokens 1, 2, 3, 4

   Future positions are set to $-\infty$ before Softmax so they receive zero attention weight ($\text{Softmax}(-\infty) = 0$):
   $$\text{Attention} = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$

3. **Cross-Attention (Encoder-Decoder models only):** Attends to the encoder's output using decoder queries ($Q_d$) and encoder keys/values ($K_e, V_e$):
   $$\text{CrossAttention} = \text{Softmax}\left(\frac{Q_dK_e^T}{\sqrt{d_k}}\right)V_e$$
   *(Note: Decoder-only models like GPT omit this layer because they have no encoder.)*
4. **Feed-Forward Network:** Applies an FFN with residual connections and layer normalization.
5. **Linear Layer + Softmax:** Projects the final hidden state $h$ into vocabulary logits to compute next-token probabilities, selecting the output via greedy decoding, sampling, or beam search:
   $$P(\text{next token}) = \text{Softmax}(W_oh + b)$$

- **Applications:** Text generation, conversational AI, creative writing, code generation.
- **Examples:** GPT, LLaMA, Gemma, SmolLM.

---

## 4. Encoder-Decoder Architecture (Seq2Seq)

Sequence-to-Sequence (Seq2Seq) models pair an encoder and a decoder to map an input sequence to a distinct output sequence.

**Example (Machine Translation):**
- **Input (English):** `I love machine learning`
- **Output (French):** `J'aime l'apprentissage automatique`

### Workflow

1. **Encoder:** Processes the full source sequence bidirectionally to produce $H_e = [h_1, h_2, \ldots, h_T]$.
2. **Decoder Input:** Starts with a beginning-of-sequence token (`<BOS>`) followed by previously generated target tokens.
3. **Masked Self-Attention:** Models dependencies among target tokens generated so far without looking ahead.
4. **Cross-Attention:** Aligns target queries with source representations:
   $$Q = H_dW_Q, \quad K = H_eW_K, \quad V = H_eW_V$$
   $$\text{CrossAttention} = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
5. **FFN & Output Projection:** Passes representations through an FFN, linear layer, and Softmax, generating tokens autoregressively until an end-of-sequence token (`<EOS>`) is produced.

---

## 5. Training vs. Inference in Seq2Seq

### Training: Teacher Forcing

During training, the decoder receives the ground-truth previous tokens as input rather than its own predictions, while causal masking prevents it from seeing future tokens. Loss is computed via cross-entropy against the target sequence (e.g., `J'aime l'apprentissage automatique`):

| Decoder Input | Target Prediction |
| :--- | :--- |
| `<BOS>` | `J'aime` |
| `<BOS> J'aime` | `l'apprentissage` |
| `<BOS> J'aime l'apprentissage` | `automatique` |
| `<BOS> J'aime l'apprentissage automatique` | `<EOS>` |

### Inference: Autoregressive Generation

At inference time, ground-truth targets are unavailable, so generation proceeds iteratively:

1. Feed `<BOS>` into the decoder.
2. Predict the next token and append it to the input sequence.
3. Repeat until `<EOS>` or a maximum length limit is reached.

---

## 6. Self-Attention vs. Cross-Attention

- **Self-Attention:** $Q$, $K$, and $V$ all originate from the **same** sequence ($Q = XW_Q$, $K = XW_K$, $V = XW_V$) to capture internal token relationships.
- **Cross-Attention:** $Q$ comes from the **decoder**, while $K$ and $V$ come from the **encoder**, allowing the decoder to extract relevant context from the source input.

---

## 7. Architecture & Model Comparison

### Architectural Differences

| Feature | Encoder-only | Decoder-only | Encoder-Decoder |
| :--- | :--- | :--- | :--- |
| **Primary purpose** | Understanding | Generation | Sequence transformation |
| **Self-attention** | Bidirectional | Causal | Encoder: bidirectional; Decoder: causal |
| **Causal mask** | No | Yes | Yes (in decoder) |
| **Cross-attention** | No | No | Yes |
| **Input** | Source sequence | Context / prefix | Source sequence + target prefix |
| **Output** | Contextual representations | Next-token probabilities | Generated target sequence |

### Notable Models

| Model | Architecture | Common Tasks |
| :--- | :--- | :--- |
| **BERT** | Encoder-only | Classification, NER, extractive QA |
| **DistilBERT** | Encoder-only | Classification, NER |
| **ModernBERT** | Encoder-only | Classification, retrieval, long-context understanding |
| **GPT** | Decoder-only | Text generation, conversational AI |
| **LLaMA** | Decoder-only | Text generation, reasoning, conversational AI |
| **Gemma** | Decoder-only | Text generation, instruction following |
| **SmolLM** | Decoder-only | Lightweight language generation |
| **BART** | Encoder-Decoder | Summarization, text generation |
| **T5** | Encoder-Decoder | Translation, summarization, QA |
| **Marian** | Encoder-Decoder | Machine translation |
| **mBART** | Encoder-Decoder | Multilingual translation and generation |

---

## 8. Choosing the Right Architecture

- **Choose Encoder-only** when you need deep bidirectional understanding or embeddings of an input (e.g., classification, NER, search/retrieval).
- **Choose Decoder-only** when you need open-ended continuation, reasoning, or code/text generation from a prompt.
- **Choose Encoder-Decoder** when you need to condition generation heavily on a distinct input sequence (e.g., translation, summarization, rewriting).

---

## 9. Key Takeaways

- **Bidirectional vs. Causal:** Encoders see the full context at once; decoders mask future tokens to preserve autoregressive generation.
- **Cross-Attention is the Bridge:** It connects encoder representations to decoder queries in Seq2Seq models.
- **Historical Context:** The original Transformer (Vaswani et al., 2017) was an encoder-decoder model; BERT popularized encoder-only models, while GPT popularized decoder-only models.
- **Core Intuition:**
  - **Encoder** = Understand the input.
  - **Decoder** = Generate the output.
  - **Encoder-Decoder** = Understand an input and transform it into a related output.

---

## 10. Recommended Implementation Order

1. Tokenization and token embeddings
2. Positional encoding
3. Single-head scaled dot-product attention
4. Multi-head attention
5. Causal masking
6. Feed-forward network and LayerNorm
7. Encoder and decoder blocks
8. Complete GPT-style decoder-only model
9. Full encoder-decoder Seq2Seq model
