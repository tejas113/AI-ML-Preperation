# Transformers: End to End (in Simple English)

Read this like a story, from top to bottom. Each section starts where the previous one ended. After each section, stop and explain it aloud in your own words. A few formulas and small examples are kept separate so that you can see them clearly.

---

## 1. The problem we are trying to solve

Language depends on order and context. Look at the sentence "The animal did not cross the street because it was too tired." To understand it, you must know that "it" means the animal. A model that works with language must therefore connect words that may be far apart, and it must care about the order in which words appear.

Before Transformers, the common tool was the **Recurrent Neural Network**, or **RNN**. An RNN reads a sentence one word at a time. After each word it updates a memory, called the **hidden state**, and passes that memory to the next step. This sounds natural, because people also read from left to right, but it causes trouble. The model cannot process the tenth word until it has finished the first nine, so training is slow and cannot make full use of a GPU, which is good at doing many things at once. Information from early words also tends to fade as the sentence gets longer. During training, the learning signal has to travel backward through every step, and it often becomes extremely small along the way. This is the **vanishing gradient** problem. In the basic translation setup there was one more weakness: the whole input sentence had to be squeezed into a single vector before translation began.

The **LSTM** improved on the RNN by adding gates that decide what to remember and what to forget. It helped a lot, but it still read one word at a time and still struggled with very long text. Attention was first added on top of these models so that the output side could look back at all input words.

In 2017, the paper "Attention Is All You Need" took a bigger step. It removed recurrence completely and let every word look directly at every other word. This design is the **Transformer**. It allows parallel processing during training, creates direct links between distant words, and scales very well to large models. The price, as we will see later, is that cost grows quickly as the text gets longer.

## 2. The big picture

A Transformer language model has one main job, which is to predict the next piece of text. Suppose the input is "The cat sat on the". The text is first cut into small pieces called tokens. Each token is turned into a list of numbers. Information about word order is included. These numbers then pass through a stack of identical blocks. Finally, the model produces a probability for every possible next token, and "mat" might come out as a likely choice.

```
text → tokens → vectors (+ order) → many Transformer blocks → probabilities → next token
```

Each block has two main parts. The **attention** part lets tokens share information with each other. The **feed-forward** part lets each token process what it has gathered. If you remember only one line, remember this: attention is communication between tokens, and feed-forward is thinking inside each token.

We will now follow the same path, step by step, beginning with the raw text.

## 3. Tokenization: cutting text into pieces

A computer cannot work with text directly, so the first step is to break it into **tokens**. A token can be a whole word, a part of a word, or a single character. For example, "unhappiness" might be split into "un", "happi" and "ness", although every tokenizer splits in its own way.

You may wonder why we do not simply use whole words. The reason is that there are too many words, and new words or spelling mistakes would be unknown to the model. Using single characters solves that, but then sentences become very long, and long sequences are expensive. The practical middle path is to use **subwords**. Common words stay whole, and rare words are built from smaller pieces.

The best known method is **Byte Pair Encoding**, or **BPE**, used by the GPT family and Llama 3. It starts with small units such as characters and repeatedly joins the pair that appears together most often. If the training text contains "lower" many times, it might first join "l" and "o", then join "lo" with "w", and later join "e" with "r", giving the pieces "low" and "er". **WordPiece**, used by BERT, is similar but chooses merges based on how much they improve the likelihood of the training text. **SentencePiece** is a tokenizer library that works directly on raw text, which is helpful for languages that do not put spaces between words.

Tokenizers also add **special tokens** that mark things such as the start or end of a text. A padding token is used to make sentences in a batch the same length. At the end of this step, every token is replaced by a number called its **token ID**.

## 4. Embeddings: giving tokens meaning

A token ID such as 4521 is only a label and says nothing about meaning. So the model keeps a large table called the **embedding matrix**. It has one row for every token in the vocabulary, and each row is a vector, which is simply a list of numbers. The length of this vector is called the model dimension, written as **d_model**. To embed a token, the model just picks the row that matches its ID.

These numbers are not written by hand. They are learned during training, and tokens used in similar ways end up with similar vectors. The vector for "king" becomes closer to "queen" than to "banana".

There is a limitation at this stage. The word "bank" gets the same starting vector in "river bank" and in "money bank". It is attention, later on, that changes this vector according to the surrounding words and produces a **contextual** representation.

## 5. Positional encoding: telling the model about order

"Dog bites man" and "Man bites dog" contain the same words but mean very different things. Self-attention on its own has no sense of order, so we must supply it.

The original Transformer used **sinusoidal positional encoding**. For each position it creates a vector made of sine and cosine waves of different speeds, and adds that vector to the token embedding.

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Think of a clock. The second, minute and hour hands move at different speeds, and together they identify a particular time. In the same way, many waves together identify a particular position. This method needs no learned parameters.

Another choice, used in BERT and GPT-2, is **learned positional embeddings**, where the model learns one vector for each position. It is simple, but it has nothing to offer for positions longer than those it was built and trained with.

Most modern models, including Llama, use **Rotary Position Embedding**, or **RoPE**. Instead of adding something to the embedding, RoPE rotates the query and key vectors (explained in the next section) by an angle that depends on the position. When a query and a key are compared, the result depends on how far apart the two tokens are. This gives the effect of relative position, and it is applied inside attention in every layer. With extra techniques such as position interpolation, it can also be stretched to longer contexts.

Now each token carries both meaning and a sense of position. The next step is to let the tokens talk to each other.

## 6. Self-attention: the main idea

In **self-attention**, each token asks, "Which other tokens matter for understanding me?" In our earlier sentence, the token "it" should pay strong attention to "animal".

To do this, every token creates three vectors called **query**, **key** and **value**. Imagine a library. The query is what you are searching for. The key is the label on each book that you compare your search against. The value is the content of the book that you actually take away. For a token, the query says what it is looking for, the key says what it offers for matching, and the value is the information it will share.

These three vectors are produced by multiplying the token's vector by three different matrices that the model learns.

```
Q = X · W_Q        K = X · W_K        V = X · W_V
```

It is natural to ask why queries and keys need separate matrices. What a token is searching for is usually different from what it offers. If the same matrix were used for both, the score from token A to token B would always equal the score from B to A. Language is not that symmetric. The word "it" needs "animal" much more than "animal" needs "it".

## 7. Self-attention: the math with a worked example

The whole operation fits in one formula.

```
Attention(Q, K, V) = softmax( Q · Kᵀ / √d_k ) · V
```

It has four steps. First, score each key against the query by taking their **dot product**, which is large when two vectors point in a similar direction and are big. Second, divide the scores by the square root of d_k, where d_k is the length of the key vector. Third, apply **softmax**, which turns the scores into positive weights that add up to one. Fourth, take the weighted sum of the value vectors.

Let us do this with small made-up numbers. We want a new vector for the token "it", and we compare it with three tokens: "cat", "sat" and "it" itself. Here d_k is 2.

```
Query of "it":  [2, 0]

            Key        Value
cat        [2, 0]     [10, 0]
sat        [0, 2]     [0, 10]
it         [1, 1]     [5, 5]
```

The dot products are 4 for "cat", 0 for "sat" and 2 for "it". Dividing by the square root of 2, which is about 1.414, gives about 2.83, 0 and 1.41. Softmax raises e to each of these numbers, giving about 16.92, 1 and 4.11, and then divides each by their total of about 22.03. The weights are therefore about 0.768, 0.045 and 0.187.

```
new "it" = 0.768×[10,0] + 0.045×[0,10] + 0.187×[5,5]  ≈  [8.6, 1.4]
```

The new vector for "it" is now made mostly of information from "cat". That is attention: a token rebuilds itself from the tokens it finds important.

In a real model this happens for all tokens at once using matrices. With n tokens, Q and K each have n rows, and multiplying Q by the transpose of K gives an n by n grid of scores, one for every pair of tokens. Multiplying the weights by V then gives one new vector for each token.

## 8. Why we divide by the square root of d_k

Suppose the numbers inside a query and a key are independent, with an average of 0 and a variance of 1. A dot product adds up d_k such products, so its variance is d_k and its typical size is the square root of d_k. When d_k is large, the scores become large. Softmax then gives almost all the weight to one token and almost nothing to the others. In this saturated region the gradients are close to zero, so the model learns very slowly. Dividing by the square root of d_k brings the variance back to about 1 and keeps training healthy.

In an interview you can say: "Scaling stops softmax from saturating, so the gradients stay useful."

## 9. Masking: controlling who can look at whom

Sometimes a token must not look at certain other tokens. We arrange this by setting those scores to negative infinity before softmax, which makes their weights exactly zero.

A **padding mask** hides the empty padding tokens that were added only to make sentences equal in length. A **causal mask**, also called a look-ahead mask, hides the future. When a model is learning to predict the next word, the word at position three may look at positions one, two and three, but not at anything after them.

```
            The  cat  sat  down
The          ✓    ✗    ✗    ✗
cat          ✓    ✓    ✗    ✗
sat          ✓    ✓    ✓    ✗
down         ✓    ✓    ✓    ✓
```

Without this mask the model would cheat during training by reading the answer it is supposed to predict.

## 10. Multi-head attention: many points of view

One attention operation produces only one pattern of weights, but a sentence contains many kinds of relationships at the same time. So the Transformer runs several attention operations in parallel, each called a **head**. Every head has its own way of forming queries, keys and values. One head might learn to follow grammar, another might track what pronouns refer to, and another might focus on nearby words. Nobody assigns these roles. They emerge during training, and many heads are hard to interpret.

The outputs of all heads are joined together and passed through one more learned matrix called **W_O**, which mixes what the different heads found.

Each head works on a smaller vector. The size of each is d_model divided by the number of heads. In the original paper, d_model was 512 with 8 heads, so each head used 64 dimensions. Because the heads are smaller, the total cost is about the same as that of a single large head.

## 11. The feed-forward network: thinking after listening

After attention has gathered information, each token passes through a small neural network called the **feed-forward network**, or **FFN**. It is applied to each token separately, using the same weights for every token. It first expands the vector to a larger size, often about four times, applies a non-linear function, and then shrinks it back.

```
FFN(x) = W2 · activation(W1 · x)
```

Why is this needed? Attention mainly mixes information from different tokens using weighted averages. The FFN adds rich non-linear processing, which lets the model learn complex patterns. It also holds a large share of the model's parameters, and research suggests that much factual knowledge is stored there.

The non-linear function is called the **activation**. The original Transformer used **ReLU**, which simply turns negative numbers into zero. BERT and GPT models use **GELU**, a smoother version. Llama and many modern models use **SwiGLU**, in which one path acts as a gate that controls how much of the other path gets through.

## 12. Residual connections and normalization

A Transformer stacks many layers, and deep networks are hard to train. Two simple ideas make it possible.

The first is the **residual connection**. Instead of replacing its input, each sublayer adds its result to the input.

```
output = x + Sublayer(x)
```

This means a layer only needs to learn what to change, much as editing a draft is easier than writing a new one from nothing. It also gives gradients a direct road back through the network, and it keeps the original information from being lost.

The second is **normalization**, which keeps the numbers in a stable range. **Layer normalization** looks at one token at a time, subtracts the mean of its features, divides by their standard deviation, and then applies a learned scale and shift. Batch normalization, which is common in image models, is a poor fit for text because it calculates statistics across the batch, while text has different lengths, batches may be small, and during generation there may be only one sentence. Many modern models use **RMSNorm**, a cheaper version that skips subtracting the mean and only rescales by the root mean square.

The place of normalization also matters. The original design normalized after adding the residual, which is called **post-norm**. Most modern models normalize the input before it enters the sublayer, which is called **pre-norm**. Pre-norm trains more stably in deep models because the residual road stays clean.

```
post-norm:  Norm( x + Sublayer(x) )
pre-norm:   x + Sublayer( Norm(x) )
```

## 13. The encoder: understanding the input

Now we can assemble a full block. An **encoder** block contains multi-head self-attention followed by a feed-forward network, and each of them has a residual connection and normalization. The original paper stacked six such blocks.

The encoder uses no causal mask, so every token can look both left and right. We call this **bidirectional**. Its job is to understand the input, and its output is one information-rich vector for each token.

## 14. The decoder and cross-attention: producing the output

The **decoder** generates output one token at a time. In the original design, each decoder block has three parts. The first is masked self-attention, where each output token looks only at itself and earlier output tokens. The second is **cross-attention**, where the decoder looks at what the encoder produced. The third is the feed-forward network.

In cross-attention, the queries come from the decoder, while the keys and values come from the encoder output. Imagine translating English into French. While writing the next French word, the decoder sends out a query that effectively asks which English words matter right now, and it collects information from those words.

## 15. Three families of Transformers

Not every model uses both halves. **Encoder-only** models such as BERT and RoBERTa read in both directions and are good at understanding tasks, such as classifying text, finding names of people and places, or creating embeddings for search. **Decoder-only** models such as GPT and Llama can see only the past and are built for generating text and chatting. They have no cross-attention because there is no encoder to look at. **Encoder-decoder** models such as T5, BART and the original Transformer use both halves and suit tasks that turn one text into another, such as translation and summarization.

## 16. The output layer: from vectors to words

After the last block, we have a vector for each position. To choose a word, a final linear layer turns this vector into one score for every token in the vocabulary. These raw scores are called **logits**. Softmax converts them into probabilities. For our example, "mat" might get the highest probability, with "floor" and "sofa" behind it. Some models reuse the embedding matrix as this output layer to save parameters, which is known as **weight tying**.

## 17. How a Transformer learns

Training usually starts with **pre-training** on a very large amount of text. The most common goal for models like GPT and Llama is **causal language modelling**, which means predicting the next token. BERT uses **masked language modelling**, where some words are hidden and the model guesses them. T5 hides whole chunks of text and learns to generate them. All of these are **self-supervised**, because the text itself provides the correct answers and no human labelling is needed.

One sentence gives many training examples at once. If the input is "The cat sat on", the targets at each position are "cat", "sat", "on" and "mat". Thanks to the causal mask, all positions can be trained in parallel. The model is always given the correct earlier words, not its own guesses, and this is called **teacher forcing**.

To measure how wrong the model is, we use **cross-entropy loss**.

```
loss = − log( probability the model gave to the correct token )
```

If the correct token received a probability of 0.9, the loss is small, about 0.11. If it received only 0.1, the loss is large, about 2.30. A related measure called **perplexity** is e raised to the average loss. Lower is better, and you can think of it as roughly how many choices the model is confused between.

Learning then follows a loop. The model makes predictions, the loss is calculated, **backpropagation** works out how each weight contributed to the error, and an **optimizer** updates the weights. Transformers commonly use the **AdamW** optimizer, which adjusts the step size for each parameter and applies weight decay properly. The learning rate usually starts small and rises, which is called **warmup**, to avoid instability at the beginning, and later it is slowly reduced. **Dropout** randomly switches off some units to reduce overfitting. **Gradient clipping** prevents very large updates. **Mixed precision** uses 16-bit numbers for much of the work to save memory and time, and **gradient accumulation** imitates a large batch by adding up gradients from several small ones.

A pre-trained model knows language but is not yet a helpful assistant. It may then be **fine-tuned** for a task or domain, **instruction tuned** so that it follows instructions, and **aligned** with human preferences using methods such as RLHF or DPO.

## 18. How a trained model writes text

Generation is a loop. The model reads the prompt, predicts the next token, adds that token to the text, and predicts again. It stops when it produces an end token or reaches a length limit. This is called **autoregressive** generation.

At each step we must choose a token from the probabilities. **Greedy decoding** always takes the most likely one, which is predictable but can become repetitive. **Beam search** keeps several of the best partial sentences and is useful for tasks like translation. **Sampling** picks a token randomly according to the probabilities, which gives more variety.

Sampling is usually controlled. **Temperature** divides the logits before softmax. A temperature below 1 makes the model more focused and safe, a value above 1 makes it more adventurous and more likely to make mistakes, and a value near zero behaves almost like greedy decoding. **Top-k** sampling considers only the k most likely tokens. **Top-p** sampling, also called nucleus sampling, considers the smallest group of tokens whose probabilities add up to p, so the size of the group changes with the situation.

## 19. The KV cache: not repeating work

To produce token 101, the model needs attention over the first 100 tokens. To produce token 102, it needs the first 101. Computing everything again each time would be very wasteful. Because of the causal mask, the keys and values of earlier tokens never change, so we can save them. This saved memory is the **KV cache**. At each new step, the model computes the query, key and value only for the newest token, adds the new key and value to the cache, and compares the new query with all cached keys.

The cache makes generation much faster but uses more memory. Its size grows with the number of layers, the sequence length and the number of requests in a batch.

```
cache size ≈ 2 × layers × KV heads × head size × length × batch × bytes per number
```

The 2 is there because we store both keys and values.

Generation therefore has two phases. In **prefill**, the whole prompt is processed in parallel, and the speed is usually limited by the GPU's computing power. In **decode**, tokens are produced one at a time, and the speed is usually limited by how fast data can be read from memory. Two common measurements are **time to first token** and **tokens per second**.

## 20. The cost of a Transformer

Let n be the number of tokens and d the model size. Comparing every token with every other token costs on the order of n² × d. The projections for queries, keys, values and outputs, and the feed-forward network, cost on the order of n × d². So if you double the context length, the attention comparison work becomes about four times larger, and in standard attention the memory for the score grid also grows about four times. With a KV cache, the attention for each new token costs on the order of n × d, instead of redoing all pairs.

It is also useful to know where the parameters are. Ignoring biases and normalization, the attention part of a block has about 4d² parameters, while a feed-forward network that expands four times has about 8d². So roughly two thirds of the block's parameters sit in the feed-forward network.

## 21. Making Transformers faster and cheaper

Much research aims to reduce this cost. **FlashAttention** computes exact attention in small pieces without storing the full score grid in the GPU's slower main memory. It is faster and uses far less memory, although the amount of calculation still grows with n².

Another group of ideas shrinks the KV cache. In ordinary multi-head attention, every query head has its own keys and values. In **Multi-Query Attention**, all query heads share a single set, which makes the cache very small but may lose some quality. **Grouped-Query Attention** is the middle path, where each group of query heads shares one set. For example, 8 query heads might share 2 sets of keys and values. Llama 3 uses this method.

**Sliding-window attention** lets a layer look only at recent tokens, so cost grows in a straight line with length. **Mixture of Experts** uses several feed-forward networks and a router that sends each token to only a few of them, giving more capacity without using all of it every time.

There are also ways to shrink or speed up a model after or around training. **Quantization** stores numbers with fewer bits. **Pruning** removes less useful weights. **Distillation** trains a small model to imitate a large one. In **speculative decoding**, a small model drafts several tokens and the large model checks them. When serving many users, **continuous batching** adds and removes requests from a running batch so the hardware stays busy.

## 22. How modern models differ from the original

The 2017 Transformer was an encoder-decoder with sinusoidal positions, layer normalization placed after each sublayer, ReLU activation and ordinary multi-head attention. A typical modern large language model in the Llama style is decoder-only. It uses RoPE for position, RMSNorm placed before each sublayer, SwiGLU in the feed-forward network and, often, grouped-query attention. The central idea of attention is still the same.

## 23. Transformers for images

The same design works for images in the **Vision Transformer**, or **ViT**. The image is cut into small square patches, for example 16 by 16 pixels. Each patch is flattened and turned into a vector, position information is added, and the patches are processed like tokens by a Transformer encoder. A convolutional network starts by looking at small local areas and has a built-in assumption that nearby pixels are related. A ViT can look across all patches from the first layer and assumes much less, so it generally needs more data or a pre-trained starting point.

## 24. Limitations

Transformers have real weaknesses. Attention cost grows quadratically, which makes long context expensive. Models can **hallucinate**, producing fluent but wrong answers, because they are trained to produce likely text and not to guarantee truth. They do not know about events after their training data, which is one reason to use retrieval. Training them needs a lot of data and computing power, their decisions are hard to interpret, and in very long inputs, information in the middle is often used less well than information at the start or end.

## 25. The full journey of one sentence

Let us follow "The cat sat on the" through a modern decoder model. The tokenizer splits the sentence and produces token IDs. The embedding table turns each ID into a vector. Inside every block, the vectors are normalized, then queries, keys and values are created and divided among the heads, with RoPE supplying position. Scores are computed, scaled, masked so no token sees the future, and passed through softmax. The values are mixed, the heads are joined, and the result is added back to the input. The vectors are normalized again, passed through the feed-forward network, and added back once more. After the last block comes a final normalization, then the linear layer produces logits and softmax produces probabilities. A decoding method picks "mat". That token is added to the input, the keys and values are kept in the cache, and the process repeats.

Try to tell this story from memory in about three minutes. If you can do it smoothly, you understand the Transformer.

## 26. Following the shapes

Interviewers often check whether you can follow the sizes of the data. Suppose there are 5 tokens, d_model is 512 and there are 8 heads. The input is a grid of 5 by 512. In each head, Q, K and V are each 5 by 64. Multiplying Q by the transpose of K gives a 5 by 5 grid of scores. After softmax, multiplying by V gives 5 by 64. Joining the 8 heads gives 5 by 512 again, and W_O keeps that shape. The feed-forward network expands to 5 by 2048 and returns to 5 by 512. Because input and output shapes match, blocks can be stacked and residual additions work. Finally, with a vocabulary of 50,000 tokens, the output layer gives 5 by 50,000 logits. In real training there is also a batch dimension in front.

## 27. Emerging abilities and scale

As models grew, researchers noticed regular patterns called **scaling laws**: the loss falls in a fairly predictable way as we increase parameters, data and computing power. Later work, often called **Chinchilla**, showed that many large models had been trained on too little data for their size, and that data and parameters should grow together.

Large models also show **in-context learning**. If you place a few examples in the prompt, the model follows the pattern without any change to its weights. This is the basis of few-shot prompting, and it is different from fine-tuning, which does change weights.

## 28. Mixture of Experts, a closer look

In a Mixture of Experts layer, the single feed-forward network is replaced by many. A small **router** scores the experts for each token and sends the token to the best few. The model therefore holds a very large number of parameters but uses only a part of them for each token. The difficulties are that some experts may receive most of the traffic while others learn little, so training adds ways to **balance the load**, and that all experts must still be stored in memory, which complicates serving.

## 29. Weaknesses that tokenization explains

Some odd mistakes come from tokens. A model may struggle to count the letters in a word because it sees pieces and not individual letters. Arithmetic can suffer because numbers are split unevenly. Some languages need many more tokens than English for the same meaning, which makes them costlier and uses up the context faster. A small change such as a leading space can produce a different token.

## 30. Common confusions to clear up

**Attention weights are not a full explanation** of a model's decision. They show where information was mixed in one head of one layer, but the final answer depends on many layers working together.

**Encoder and decoder differ mainly in what they can see.** The underlying attention operation is the same.

**Training is parallel, but generation is sequential.** During training the correct previous tokens are already known, so all positions can be computed at once. During generation each token depends on the one just produced.

**A longer context window does not guarantee better use of it.** The model may accept a long input and still overlook details in it.

## 31. Interview questions with answers

Read each question, say your own answer aloud, and only then read the answer.

**Why are Transformers better than RNNs?** They process tokens in parallel during training and connect distant tokens directly. The trade-off is that cost grows quadratically with sequence length.

**Can you explain self-attention simply?** Each token compares its query with the keys of other tokens, turns the scores into weights, and takes a weighted mix of their values. In this way it gathers the context it needs.

**Why do we divide by the square root of d_k?** The variance of the dot product grows with d_k. Large scores push softmax into saturation, where gradients are tiny.

**Why use multiple heads?** Different heads can capture different kinds of relationships at the same time, each in its own smaller space.

**Why is positional information needed?** Self-attention by itself does not know order. Without position or masking, shuffling the input words would simply shuffle the outputs in the same way.

**What is the difference between self-attention and cross-attention?** In self-attention, queries, keys and values come from the same sequence. In cross-attention, queries come from the decoder, while keys and values come from the encoder.

**Why layer normalization instead of batch normalization?** Layer normalization works on each token separately, so it does not depend on batch size or on the lengths of other sentences.

**Why are residual connections important?** They give gradients a direct path through many layers and let each layer learn only a change to its input.

**What does the feed-forward network do?** It applies non-linear processing to each token after attention has gathered context.

**How do BERT and GPT differ?** BERT is an encoder that reads both directions and learns by guessing hidden words, so it suits understanding tasks. GPT is a decoder that sees only the past and learns by predicting the next token, so it suits generation.

**What is a KV cache?** It stores the keys and values of earlier tokens so they are not recomputed during generation. It trades memory for speed.

**How are top-k and top-p different?** Top-k keeps a fixed number of candidates. Top-p keeps however many candidates are needed to reach a total probability of p.

**What happens if the context length is doubled?** The attention comparison work and the memory for standard attention scores grow about four times, while the KV cache roughly doubles.

**What problem does grouped-query attention solve?** It reduces the size of the KV cache, and the memory traffic during decoding, by sharing keys and values among groups of query heads.

**Is FlashAttention an approximation?** No. It computes exact attention in a memory-efficient way.

## 32. The whole idea in one paragraph

Text is cut into tokens, and each token becomes a vector that carries meaning. Position information tells the model the order. In each block, attention lets tokens share information, and the feed-forward network lets each token process it, while residual connections and normalization keep the deep stack trainable. At the end, the model gives a probability for every possible next token. Training adjusts the weights so that the correct token becomes more likely, and generation repeats the prediction one token at a time, using a cache to avoid repeated work.
