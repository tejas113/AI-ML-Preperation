# LLM Fine-Tuning: End to End (in Simple English)

Read this like a story, from top to bottom. Each section starts where the previous one ended. After each section, stop and explain it aloud in your own words.

---

## 1. What is fine-tuning?

A large language model is first **pre-trained** on an enormous amount of text, mainly by predicting the next token. After this it knows a lot about language and the world, and it is called a **base model**. A base model, however, only continues text. If you ask it a question, it may reply with more questions, because that is a reasonable way for some text to continue.

**Fine-tuning** means continuing the training on a smaller, carefully chosen dataset so that the model becomes better at what you want. It is like a graduate who already has a broad education and now takes job training. We do not teach language again. We adjust the existing knowledge toward a task, a domain, a style or a format.

## 2. When should you fine-tune?

Fine-tuning is not the first thing to try. The usual order is to begin with a good **prompt**, perhaps with a few examples in it. If the model fails because it lacks facts, especially facts that change, **RAG** is usually the better answer, because it supplies information at question time. Fine-tuning is worth it when you need consistent behaviour that prompting cannot reliably give, such as a strict output format, a particular tone, skill with domain language, or good performance from a smaller and cheaper model.

It also has costs. You need good data, computing power, evaluation and maintenance. Before starting, you should have a **baseline** score from the untuned model with a good prompt. Without it, you cannot prove that fine-tuning helped.

## 3. The kinds of fine-tuning

In **continued pre-training**, sometimes called domain adaptation, the model reads more raw text from a field, such as medical or legal documents, and keeps predicting the next token. This helps it learn the vocabulary and patterns of that field.

In **supervised fine-tuning**, often called **SFT**, the data consists of inputs paired with desired outputs. When the inputs are instructions and the outputs are good responses, it is called **instruction tuning**. This is what turns a base model into something that follows requests.

In **preference tuning**, the data shows which of two answers is better. It is used to make a model more helpful and safer, and we will return to it later.

## 4. How training actually works

Each training example is turned into tokens. The model predicts the next token at every position, and **cross-entropy loss** measures how much probability it gave to the correct one. **Backpropagation** calculates how each trainable weight contributed to the error, and an optimizer, usually **AdamW**, updates those weights. One pass through the whole dataset is called an **epoch**.

In instruction tuning, we normally want the model to learn to produce the response, not to repeat the user's question. So the loss is **masked** on the prompt part, and only the response tokens count.

Chat models also expect a particular layout, with special markers that show where the user's turn and the assistant's turn begin and end. This is called the **chat template**. Using one template during training and a different one during use is a very common cause of strange behaviour. Forgetting the end-of-sequence token is another, and it can make the model keep talking without stopping.

## 5. Inside one training step

Let us look closely at a single example. Suppose the prompt is "Capital of France?" and the desired answer is "Paris". With the chat template added, the whole thing becomes one sequence of token IDs. We make a second list called the **labels**. It is a copy of the sequence, except that every position belonging to the prompt or to padding is replaced by a special value, -100 in common PyTorch tools, which means "ignore this".

The model processes the whole sequence once with a causal mask and gives logits at every position. The output at one position is compared with the label at the **next** position, which is called **shifting**. Cross-entropy is computed for each position that is not ignored and then averaged. So the model is graded only on producing "Paris" and the end token, given the prompt before them.

Backpropagation then computes gradients for the trainable weights. **Gradient clipping** shrinks them if their overall size exceeds a limit, often 1.0. **AdamW** keeps two running averages for each weight: one of recent gradients, which gives momentum, and one of their squares, which adapts the step size. It also applies **weight decay**, pulling weights gently toward zero, separately from the gradient. Where memory is tight, **8-bit Adam** stores these averages compactly.

## 6. Preparing batches without hidden mistakes

Examples differ in length, so shorter ones are **padded**. An **attention mask** tells the model to ignore the padding, and the labels at padded positions must also be ignored. For training, padding is usually added on the right. For generating answers for a batch with a decoder model, it should be on the **left**, so that every sequence ends right where generation begins.

Many Llama-like models have no separate padding token, and people reuse the end-of-sequence token. That works only if care is taken: if all end tokens are masked in the labels, the model never learns to stop. **Truncation** is another trap. If a long example is cut from the end, the answer may disappear. Before training, decode a few prepared batches back into text and look at which tokens are actually being graded. This five-minute check catches a large share of bugs.

Chat data is usually stored as JSONL, one example per line, where each example is a list of messages with a role (system, user or assistant) and content. In a conversation with several turns, you normally compute loss on all the assistant turns.

## 7. The problem with full fine-tuning

In **full fine-tuning**, every weight in the model is updated. A model with 7 billion parameters stored in 16-bit form needs about 14 GB just to hold the weights. Training needs far more, because we must also keep gradients, optimizer statistics and the intermediate values called activations. Each fine-tuned version is also a complete copy of the model, so ten tasks mean ten large models to store and serve.

There is also the risk of **catastrophic forgetting**, where the model becomes good at the new task but loses abilities it had before.

## 8. PEFT: changing only a little

**Parameter-Efficient Fine-Tuning**, or **PEFT**, is a family of methods that freeze most of the original model and train only a small number of parameters. The word PEFT is also the name of a popular Hugging Face library that implements these methods.

In **adapter** methods, small new layers are inserted inside the network and only they are trained. In **prompt tuning**, we learn a few special "virtual token" vectors that are placed before the input. In **prefix tuning**, similar learned vectors are added to the attention keys and values in the layers. **P-tuning** is a related method for learning prompts. **IA3** learns small vectors that scale certain activations up or down. The most widely used method of all is LoRA.

## 9. LoRA

**LoRA** stands for **Low-Rank Adaptation**. Consider one weight matrix W inside the model. Full fine-tuning would learn a change of the same large size. LoRA makes the observation that the useful change can often be described with much less information. So it keeps W frozen and represents the change as the product of two thin matrices, A and B.

```
new weight = W + (alpha / r) × B × A

W is d × d  (frozen)
B is d × r  (trained)
A is r × d  (trained)
```

The number **r** is the **rank**, and it is small, such as 8, 16 or 64. Let us count. If W is 4096 by 4096, it has about 16.8 million numbers. With r equal to 8, A and B together have 2 × 4096 × 8, which is 65,536 numbers. That is less than half of one percent of the original.

The number **alpha** controls how strongly the change is applied, through the ratio alpha divided by r. At the start, B is filled with zeros, so the product is zero and the model behaves exactly like the original. Training then moves it gradually.

The **target modules** setting chooses which matrices receive LoRA. The attention projections for queries and values are a common minimum, and many setups include all attention and feed-forward projections. A higher rank gives more capacity but uses more memory and may overfit on small data. **LoRA dropout** can reduce overfitting.

LoRA has practical benefits beyond training. The saved **adapter** is tiny compared with the full model. You can keep one base model and switch between many adapters for different tasks or customers, which is called **multi-LoRA serving**. You can also **merge** the adapter into the base weights, after which there is no extra delay at inference, although you lose the easy switching.

A variation called **DoRA** separates each weight into a size and a direction and adapts them, which can improve quality at some extra cost.

## 10. LoRA in depth

Look at what happens when an input x passes through a LoRA layer.

```
output = W·x  +  (alpha / r) · B·(A·x)
```

The input is first squeezed from d numbers down to r numbers by A, then expanded back to d numbers by B. This small middle size is the "bottleneck". A starts with random values and B starts at zero. As a result, in the very first step only B receives a useful gradient; once B is no longer zero, A starts learning too. A variant called **rsLoRA** scales by alpha divided by the square root of r, which behaves better at high ranks.

Now count the trainable parameters for Llama 3.2 1B with rank 16. A LoRA matrix pair costs r times (input size plus output size). If we adapt only the query and value projections in all 16 layers, the total is about 1.7 million parameters, about 0.14 percent of the model. If we adapt all four attention projections and all three feed-forward matrices, it is about 11.3 million, about 0.9 percent. At FP32, the larger adapter takes about 45 MB.

How should you choose? Begin with rank 8 or 16 and alpha equal to r or twice r, targeting all linear layers if memory allows. If the model **underfits**, meaning training loss stays high, try more target modules, then a higher rank or a higher learning rate. If it **overfits**, improve the data first, then reduce epochs or rank, or add dropout. If the task needs new tokens or a changed output vocabulary, remember that the embedding or output layers may also need training, and those must then be saved with the adapter.

When merging, we add the scaled product B times A into W once. The merged model has the same size and speed as the original. To keep several adapters, do not merge; load them beside the shared base model.

## 11. QLoRA

LoRA reduces what we train, but the frozen base model still takes up a lot of memory. **QLoRA** solves this by storing the frozen base model in **4-bit** form, while training LoRA adapters in higher precision on top of it.

It relies on several ideas. The first is a data type called **NF4**, short for 4-bit NormalFloat. With 4 bits there are only 16 possible values, and NF4 places them to suit weights that follow a roughly bell-shaped distribution, with more values where more weights are. The second is **double quantization**. Quantizing in blocks requires storing a scaling number for each block, and QLoRA quantizes those scaling numbers too, saving more memory. The third is that weights are converted back to 16-bit on the fly when calculations are done, so the arithmetic remains reasonably precise. The original work also used **paged optimizers**, which can move optimizer data to ordinary computer memory during spikes to avoid running out of GPU memory.

The 4-bit weights themselves are never updated. Gradients flow through them into the adapters.

A 7 billion parameter model takes about 3.5 GB for its weights at 4 bits, plus some overhead, compared with about 14 GB at 16 bits. The trade-off is that training is usually somewhat slower than ordinary LoRA, and quality can be slightly lower. Also, merging an adapter trained with QLoRA into a different precision of the base model can change behaviour a little, so you should evaluate again after merging.

If someone asks you to choose, say this. Use full fine-tuning when you have plenty of data and hardware and need deep changes. Use LoRA as the sensible default. Use QLoRA when GPU memory is the limit.

## 12. QLoRA in depth

Here is the path of one calculation. The frozen weight is stored as 4-bit NF4 values. When a layer runs, a block is converted back to the compute type, usually BF16, and multiplied with the input. In parallel, the input passes through the LoRA matrices A and B in higher precision. The two results are added. During the backward pass, the gradient flows through the converted base weights to reach earlier layers, but only A and B are updated.

Before training a quantized model, some preparation is needed, and the PEFT library has a helper for it. The base weights are frozen, small layers such as normalization are kept in higher precision for stability, and input gradients are enabled so that **gradient checkpointing** works.

An approximate memory picture for a 7 billion parameter model is as follows. The 4-bit weights take around 3.5 to 4.5 GB including scales and layers left unquantized. The adapters, their gradients and optimizer values are comparatively small. The rest is activations, which grow with batch size times sequence length, plus the library's own needs. This is why such a model can often be tuned on a single GPU with 12 to 24 GB, provided the sequences and batches are kept modest.

## 13. Data: where quality is decided

The dataset usually matters more than the method. A few thousand clean and varied examples can beat a much larger messy set, although the amount needed depends on how hard the task is.

Good data is **correct**, **consistent** in format, **diverse** enough to cover the situations the model will face, and **balanced** so that one topic does not dominate. We should remove duplicates and personal or sensitive information, and check licences. The data is then split into **training**, **validation** and **test** sets. If nearly identical examples appear in both training and test data, the scores will look wonderful and mean nothing. This is called **data leakage**.

## 14. Synthetic data generation

Often we do not have enough labelled examples. In **Synthetic Data Generation**, or **SDG**, a capable model creates training examples for us.

A typical pipeline starts with the domain documents. They are cleaned and cut into chunks. A model is asked to write questions and answers, or instructions and responses, based on each chunk. Variety can be increased by asking for different question types, difficulty levels and writing styles. A method known as **Self-Instruct** starts from a few seed examples and asks a model to produce more, and **Evol-Instruct** repeatedly rewrites instructions to make them harder or broader.

Generated data must then be **filtered**. We remove duplicates, check that each answer is supported by its source chunk, reject badly formed examples, and use an LLM judge to score quality. People should review a sample, because a generator and a judge can share the same mistakes. Training repeatedly on unchecked model output can narrow variety and amplify errors. You should also confirm that the terms of the generating model allow its output to be used for training.

## 15. A synthetic data pipeline in detail

Think of the pipeline as stages, each with its own check. **Ingestion** parses documents and removes headers, footers and broken text. **Chunking** splits them into self-contained passages, and passages with too little information are dropped. **Topic modelling** groups the passages. **Sampling** decides how many examples each topic should receive.

**Generation** then uses a carefully written prompt. It includes the passage, a few high-quality examples, the required output format and the type of question wanted, such as factual, comparison, multi-step reasoning, or one that **cannot be answered** from the passage, so that the model learns to say so.

**Filtering** comes in layers, cheapest first. Rules reject wrong formats, extreme lengths and phrases such as "according to the passage", which make no sense to a real user. **Deduplication** removes exact copies by hashing and near copies by comparing embeddings and dropping pairs above a similarity threshold. A **judge model** scores groundedness, relevance and clarity. Finally, people review a random sample from every topic.

**Measurement** closes the loop. Report how many examples passed each filter, the spread across topics and question types, and the human acceptance rate. The real proof is an **ablation**: train once with and once without the synthetic data, keeping everything else the same, and compare on a test set of real, human-checked examples that the generator never saw.

## 16. BERTopic: making sure the data covers everything

If we generate questions from random chunks, popular topics get many examples and rare topics get none. **Topic modelling** shows what the knowledge base actually contains, and **BERTopic** is a widely used tool for it.

BERTopic works in steps. First, each document or chunk is turned into an **embedding**. Second, because clustering is hard in very many dimensions, **UMAP** reduces the dimensions while trying to keep nearby points nearby. Third, **HDBSCAN** finds clusters based on density. It does not need the number of clusters in advance, and it can leave points that fit nowhere as **outliers**, usually labelled as topic minus one. Fourth, to describe each cluster, BERTopic uses **class-based TF-IDF**, written c-TF-IDF. It treats all the text in a cluster as one large document and finds the words that are especially characteristic of it.

For synthetic data, this helps in several ways. We can count the chunks in each topic and sample so that every topic is represented. We can generate more for thin topics, notice redundant material, and later report evaluation scores topic by topic to find weak areas.

It has limits. Many points may become outliers. Results depend on the embedding model and settings, and can change between runs unless randomness is fixed. Very small settings create too many tiny topics, and very large ones merge different subjects. So the topics should be inspected by a person.

## 17. The mathematics of BERTopic

The class-based TF-IDF score of a word t in a topic c is roughly as follows.

```
score(t, c) = tf(t, c) × log( 1 + A / f(t) )
```

Here tf(t, c) is how often the word appears in that topic, f(t) is how often it appears across all topics, and A is the average number of words per topic. A word scores high when it is frequent in this topic and rare elsewhere.

The settings you are most likely to discuss are these. In UMAP, **n_neighbors** balances local detail against the broad picture, **n_components** is the reduced number of dimensions, often about 5, and a **random state** makes runs repeatable. In HDBSCAN, **min_cluster_size** sets the smallest group that counts as a topic, and **min_samples** controls how strictly points are treated as outliers. BERTopic also lets you **merge or reduce topics** afterwards and **reassign outliers** to the nearest topic.

To judge the topics, read the top words and sample documents, check the share of outliers, and consider **topic coherence**, whether the words of a topic belong together, and **topic diversity**, whether topics differ from one another.

## 18. Important training settings

The **learning rate** is usually the most important. Too high and the loss jumps around or the model forgets; too low and it barely changes. LoRA commonly uses higher rates than full fine-tuning. A short **warmup** followed by gradual decay is common.

**Batch size** affects memory use and how noisy the updates are. When memory is small, **gradient accumulation** adds up gradients over several small batches before updating. **Gradient checkpointing** saves memory by not storing all activations and recomputing them during the backward pass, at the cost of extra time. **Mixed precision** uses 16-bit formats such as **BF16** for much of the work. **Maximum sequence length** matters too, since examples longer than it are cut off, sometimes removing the answer without any warning.

Too many **epochs** cause overfitting. We watch the validation loss, and when training loss keeps falling while validation loss rises, we stop. This is **early stopping**.

## 19. Counting steps and choosing a schedule

The **effective batch size** is the batch per GPU times the number of accumulation steps times the number of GPUs. Suppose we have 10,000 examples, a batch of 4, accumulation of 4 and one GPU. The effective batch is 16, so one epoch has 625 optimizer steps, and 3 epochs have 1,875. If warmup is 10 percent, the learning rate rises for about the first 188 steps and then falls, often along a cosine curve.

This count matters when you compare runs. If you double the effective batch, you halve the number of updates for the same number of epochs, so the learning rate may need adjusting. Evaluate on validation data at regular step intervals and keep the **best** checkpoint, not simply the last.

For precision, **FP16** needs **loss scaling**: the loss is multiplied by a large number so that tiny gradients do not become zero, and the gradients are divided again before the update. **BF16** has a wide enough range that this is usually unnecessary.

## 20. When training is unstable

A **loss that becomes NaN** or explodes can come from a learning rate that is too high, numerical overflow in 16-bit FP16, or bad data. The remedies include lowering the learning rate, using BF16 or proper loss scaling, applying **gradient clipping** and inspecting the batches.

**Running out of memory** can be handled by reducing batch size or sequence length, using gradient accumulation and checkpointing, or moving to LoRA or QLoRA. Grouping examples of similar length reduces wasted padding.

A **loss that does not fall** may mean the adapters are not actually trainable, the labels are all masked, the learning rate is too low or the format is wrong. A useful test is to try to **overfit a tiny set** of a few examples. If the model cannot do even that, there is a bug.

**Jobs that fail partway** call for regular **checkpoints** so training can resume. For a shared platform, it also helps to validate data and settings before a job starts, give clear error messages, estimate memory needs in advance, fix library versions and random seeds, and record every run.

## 21. Training on several GPUs

When one GPU is not enough, we spread the work. In **data parallelism**, each GPU holds a copy of the model, processes different data, and the gradients are combined. **FSDP**, or Fully Sharded Data Parallel, and the related **ZeRO** methods split the model weights, gradients and optimizer data across GPUs, so much larger models fit. **Tensor parallelism** splits individual layer calculations across GPUs, and **pipeline parallelism** places different layers on different GPUs.

## 22. Fine-Tuning as a Service and NeMo Customizer

**Fine-Tuning as a Service** means offering fine-tuning as a platform. A user supplies a base model choice, a dataset and settings, and the platform does the rest. Behind the scenes there is an API that accepts requests, validation of the data, a queue and scheduler for GPU jobs, the training itself, progress tracking and logs, storage for models and adapters, evaluation and finally deployment. The hard parts are reliability, fair sharing of expensive GPUs, keeping different users' data separate and reproducing results.

**NVIDIA NeMo Customizer** is a microservice in the NVIDIA NeMo family that lets applications launch and manage fine-tuning jobs through an API, including LoRA-based customization. It is meant to work with related services for data, evaluation and serving, such as NVIDIA's NIM inference microservices. The supported models and methods change between releases, so rely on the documentation for the version you worked with.

If you are asked to design such a platform, walk through the life of one job from request to deployed model, and say what can fail at each step and how you would detect and recover from it.

## 23. Preference tuning: RLHF and DPO

SFT teaches the model to imitate good answers. Sometimes we want to teach which of several answers is better.

In **RLHF**, or Reinforcement Learning from Human Feedback, people compare answers. A **reward model** is trained to predict those preferences. The language model is then trained with reinforcement learning, often an algorithm called **PPO**, to earn higher reward, while a penalty keeps it from drifting too far from its starting behaviour.

**DPO**, or Direct Preference Optimization, is simpler. It trains directly on pairs of a preferred and a rejected answer, raising the likelihood of the first relative to the second, without a separate reward model or a reinforcement learning loop.

## 24. The mathematics of DPO

For each prompt we have a preferred answer w and a rejected answer l. We keep a frozen **reference model**, usually the SFT model, and train a copy of it. The loss is as follows.

```
loss = − log sigmoid( beta × [ (log p(w) − log p_ref(w)) − (log p(l) − log p_ref(l)) ] )
```

In words, we want the trained model to raise the likelihood of the preferred answer, compared with the reference, more than it raises that of the rejected one. The value **beta** controls how closely the model stays to the reference. Things to watch are noisy preference labels, a preference for long answers that sneaks in from the data and a drop in the probability of both answers. In classic RLHF, a **KL penalty** plays the role of keeping the model close to the reference.

## 25. Distillation

In **knowledge distillation**, a large **teacher** model helps train a smaller **student** model. The student learns from the teacher's output probabilities or from the teacher's generated answers. The goal is to keep much of the quality at a much lower cost. This is different from quantization, which keeps the same model but stores its numbers with fewer bits.

## 26. Evaluating a fine-tuned model

A falling loss does not prove that the model is useful. Compare it with the baseline on a **test set** it has never seen.

Use measures that match the task. For classification, use accuracy, precision, recall and F1. For text generation, **BLEU** and **ROUGE** compare word overlap with a reference, and **BERTScore** compares meaning using embeddings, but none of them fully measures quality. **Perplexity** shows how well the model predicts text. LLM judges and human review assess helpfulness and correctness. Also check that old abilities and safety behaviour have not got worse, and read many actual outputs yourself.

## 27. Following one fine-tuning project from start to end

Suppose we want a model that turns customer complaints into a fixed structured summary. First we define success: the output must be valid, the category must be correct and nothing may be invented. We write a good prompt and measure the base model, which gives us the baseline.

Next we prepare data. Each example holds a complaint and the ideal summary, often saved one per line in a **JSONL** file, using the model's chat format. We read many examples by hand, fix inconsistent labels and keep a test set aside. We then run a very small trial to confirm that the pipeline works and that the model can overfit a few examples.

We train with LoRA or QLoRA, watch training and validation loss, and compare a few settings, changing one thing at a time. Common starting points are a rank of 8 or 16, a learning rate around 1e-4 or 2e-4 for LoRA, and a few epochs, but these are only starting points. Finally we evaluate on the test set, read the failures, group them by type, improve the data where it is weak and repeat. After deployment we keep monitoring, because real inputs change over time. This change is called **drift**.

## 28. Why memory runs out, with numbers

Take a 7 billion parameter model. In 16-bit form the weights need about 14 GB. In full fine-tuning, the gradients need roughly the same again if kept in 16-bit, and Adam keeps two extra values for every parameter, often in 32-bit, which is about 56 GB more. Even before counting activations, the total is far beyond a single ordinary GPU.

With LoRA we keep gradients and optimizer values only for the small adapters, so those large amounts almost disappear, and the base weights and activations dominate. With QLoRA the base weights also shrink to about 3.5 GB plus overhead. Activations still grow with batch size and sequence length, so these remain the settings to reduce when memory runs out.

## 29. Evaluation with a small example

Imagine a classifier tested on 100 complaints, of which 20 are truly urgent. The model marks 25 as urgent, and 15 of those are correct. **Precision** is 15 out of 25, or 0.60, which says how often an urgent mark is right. **Recall** is 15 out of 20, or 0.75, which says how many urgent cases were caught. **F1** combines them as twice their product divided by their sum, about 0.67. Which one matters most depends on the cost of each mistake. Missing an urgent case is usually worse than a false alarm, so recall may come first.

Also consider **uncertainty**. On a small test set, a difference of one or two points may be chance. Use enough examples, repeat with different random seeds where you can and report results by category, since a good average can hide a very weak group.

## 30. Serving the result

After training you can serve the merged model, or keep the base model and load adapters. With many adapters, the server must pick the right one for each request, keep popular ones in memory and make sure one customer can never use another's adapter. Keep a **model registry** that records, for every version, the base model, data version, settings and evaluation results. This allows you to reproduce a result and to **roll back** quickly. New versions are best released to a small share of traffic first.

One more caution: fine-tuning is an unreliable way to teach many new facts. A model trained on facts it did not know may learn to answer confidently in that style even when it is unsure. For facts, prefer retrieval.

## 31. Interview questions with answers

Say your own answer aloud before reading each one.

**RAG or fine-tuning?** RAG supplies knowledge, especially changing knowledge. Fine-tuning changes behaviour and task skill. I start with prompting, measure, and choose according to the kind of failure.

**How does LoRA work?** It freezes the original weights and learns a low-rank update as the product of two small matrices. This greatly reduces trainable parameters and produces a small adapter.

**What do rank and alpha do?** Rank sets the capacity of the update. Alpha divided by rank sets how strongly the update is applied.

**What does QLoRA add?** It stores the frozen base model in 4-bit NF4 form with double quantization, computes in higher precision and trains LoRA adapters, which cuts memory greatly.

**What is the difference between PEFT and LoRA?** PEFT is the whole family of methods that train few parameters. LoRA is one member of it.

**How do you detect and reduce overfitting?** I watch for validation loss rising while training loss falls. I add better and more varied data, stop early, lower the rank or add dropout.

**How do you check synthetic data quality?** I remove duplicates, verify answers against sources, filter with a judge, review samples by hand, check topic coverage and finally measure the effect on a real test set.

**Why use BERTopic in a data pipeline?** To discover the topics in the knowledge base, so that generated data covers all of them and weak areas can be found.

**Your fine-tuned model is worse than the base model. What do you check?** The chat template and end tokens, the data quality and format, whether the adapter is loaded correctly, the learning rate, overfitting, and whether the evaluation is fair.

**What is catastrophic forgetting and how do you reduce it?** The model loses earlier abilities while learning new ones. Using PEFT, a gentle learning rate and mixing in some general examples can help.

**How is DPO different from RLHF?** DPO learns directly from preference pairs, while classic RLHF first trains a reward model and then optimises against it with reinforcement learning.

## 32. The whole idea in one paragraph

Fine-tuning takes a pre-trained model and adjusts it for a purpose. Because updating every weight is expensive, PEFT methods train only a few parameters. LoRA learns a small low-rank change on top of frozen weights, and QLoRA also stores those frozen weights in 4 bits. Success depends mostly on data, which can be generated synthetically if it is filtered carefully and covers the topics well, for example with the help of BERTopic. Stable training needs sensible settings and good debugging habits, and the final judgment must come from evaluation against a baseline on data the model has never seen.
