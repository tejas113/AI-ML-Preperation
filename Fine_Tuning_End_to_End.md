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

## 5. The problem with full fine-tuning

In **full fine-tuning**, every weight in the model is updated. A model with 7 billion parameters stored in 16-bit form needs about 14 GB just to hold the weights. Training needs far more, because we must also keep gradients, optimizer statistics and the intermediate values called activations. Each fine-tuned version is also a complete copy of the model, so ten tasks mean ten large models to store and serve.

There is also the risk of **catastrophic forgetting**, where the model becomes good at the new task but loses abilities it had before.

## 6. PEFT: changing only a little

**Parameter-Efficient Fine-Tuning**, or **PEFT**, is a family of methods that freeze most of the original model and train only a small number of parameters. The word PEFT is also the name of a popular Hugging Face library that implements these methods.

In **adapter** methods, small new layers are inserted inside the network and only they are trained. In **prompt tuning**, we learn a few special "virtual token" vectors that are placed before the input. In **prefix tuning**, similar learned vectors are added to the attention keys and values in the layers. **P-tuning** is a related method for learning prompts. **IA3** learns small vectors that scale certain activations up or down. The most widely used method of all is LoRA.

## 7. LoRA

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

## 8. QLoRA

LoRA reduces what we train, but the frozen base model still takes up a lot of memory. **QLoRA** solves this by storing the frozen base model in **4-bit** form, while training LoRA adapters in higher precision on top of it.

It relies on several ideas. The first is a data type called **NF4**, short for 4-bit NormalFloat. With 4 bits there are only 16 possible values, and NF4 places them to suit weights that follow a roughly bell-shaped distribution, with more values where more weights are. The second is **double quantization**. Quantizing in blocks requires storing a scaling number for each block, and QLoRA quantizes those scaling numbers too, saving more memory. The third is that weights are converted back to 16-bit on the fly when calculations are done, so the arithmetic remains reasonably precise. The original work also used **paged optimizers**, which can move optimizer data to ordinary computer memory during spikes to avoid running out of GPU memory.

The 4-bit weights themselves are never updated. Gradients flow through them into the adapters.

A 7 billion parameter model takes about 3.5 GB for its weights at 4 bits, plus some overhead, compared with about 14 GB at 16 bits. The trade-off is that training is usually somewhat slower than ordinary LoRA, and quality can be slightly lower. Also, merging an adapter trained with QLoRA into a different precision of the base model can change behaviour a little, so you should evaluate again after merging.

If someone asks you to choose, say this. Use full fine-tuning when you have plenty of data and hardware and need deep changes. Use LoRA as the sensible default. Use QLoRA when GPU memory is the limit.

## 9. Data: where quality is decided

The dataset usually matters more than the method. A few thousand clean and varied examples can beat a much larger messy set, although the amount needed depends on how hard the task is.

Good data is **correct**, **consistent** in format, **diverse** enough to cover the situations the model will face, and **balanced** so that one topic does not dominate. We should remove duplicates and personal or sensitive information, and check licences. The data is then split into **training**, **validation** and **test** sets. If nearly identical examples appear in both training and test data, the scores will look wonderful and mean nothing. This is called **data leakage**.

## 10. Synthetic data generation

Often we do not have enough labelled examples. In **Synthetic Data Generation**, or **SDG**, a capable model creates training examples for us.

A typical pipeline starts with the domain documents. They are cleaned and cut into chunks. A model is asked to write questions and answers, or instructions and responses, based on each chunk. Variety can be increased by asking for different question types, difficulty levels and writing styles. A method known as **Self-Instruct** starts from a few seed examples and asks a model to produce more, and **Evol-Instruct** repeatedly rewrites instructions to make them harder or broader.

Generated data must then be **filtered**. We remove duplicates, check that each answer is supported by its source chunk, reject badly formed examples, and use an LLM judge to score quality. People should review a sample, because a generator and a judge can share the same mistakes. Training repeatedly on unchecked model output can narrow variety and amplify errors. You should also confirm that the terms of the generating model allow its output to be used for training.

## 11. BERTopic: making sure the data covers everything

If we generate questions from random chunks, popular topics get many examples and rare topics get none. **Topic modelling** shows what the knowledge base actually contains, and **BERTopic** is a widely used tool for it.

BERTopic works in steps. First, each document or chunk is turned into an **embedding**. Second, because clustering is hard in very many dimensions, **UMAP** reduces the dimensions while trying to keep nearby points nearby. Third, **HDBSCAN** finds clusters based on density. It does not need the number of clusters in advance, and it can leave points that fit nowhere as **outliers**, usually labelled as topic minus one. Fourth, to describe each cluster, BERTopic uses **class-based TF-IDF**, written c-TF-IDF. It treats all the text in a cluster as one large document and finds the words that are especially characteristic of it.

For synthetic data, this helps in several ways. We can count the chunks in each topic and sample so that every topic is represented. We can generate more for thin topics, notice redundant material, and later report evaluation scores topic by topic to find weak areas.

It has limits. Many points may become outliers. Results depend on the embedding model and settings, and can change between runs unless randomness is fixed. Very small settings create too many tiny topics, and very large ones merge different subjects. So the topics should be inspected by a person.

## 12. Important training settings

The **learning rate** is usually the most important. Too high and the loss jumps around or the model forgets; too low and it barely changes. LoRA commonly uses higher rates than full fine-tuning. A short **warmup** followed by gradual decay is common.

**Batch size** affects memory use and how noisy the updates are. When memory is small, **gradient accumulation** adds up gradients over several small batches before updating. **Gradient checkpointing** saves memory by not storing all activations and recomputing them during the backward pass, at the cost of extra time. **Mixed precision** uses 16-bit formats such as **BF16** for much of the work. **Maximum sequence length** matters too, since examples longer than it are cut off, sometimes removing the answer without any warning.

Too many **epochs** cause overfitting. We watch the validation loss, and when training loss keeps falling while validation loss rises, we stop. This is **early stopping**.

## 13. When training is unstable

A **loss that becomes NaN** or explodes can come from a learning rate that is too high, numerical overflow in 16-bit FP16, or bad data. The remedies include lowering the learning rate, using BF16 or proper loss scaling, applying **gradient clipping** and inspecting the batches.

**Running out of memory** can be handled by reducing batch size or sequence length, using gradient accumulation and checkpointing, or moving to LoRA or QLoRA. Grouping examples of similar length reduces wasted padding.

A **loss that does not fall** may mean the adapters are not actually trainable, the labels are all masked, the learning rate is too low or the format is wrong. A useful test is to try to **overfit a tiny set** of a few examples. If the model cannot do even that, there is a bug.

**Jobs that fail partway** call for regular **checkpoints** so training can resume. For a shared platform, it also helps to validate data and settings before a job starts, give clear error messages, estimate memory needs in advance, fix library versions and random seeds, and record every run.

## 14. Training on several GPUs

When one GPU is not enough, we spread the work. In **data parallelism**, each GPU holds a copy of the model, processes different data, and the gradients are combined. **FSDP**, or Fully Sharded Data Parallel, and the related **ZeRO** methods split the model weights, gradients and optimizer data across GPUs, so much larger models fit. **Tensor parallelism** splits individual layer calculations across GPUs, and **pipeline parallelism** places different layers on different GPUs.

## 15. Fine-Tuning as a Service and NeMo Customizer

**Fine-Tuning as a Service** means offering fine-tuning as a platform. A user supplies a base model choice, a dataset and settings, and the platform does the rest. Behind the scenes there is an API that accepts requests, validation of the data, a queue and scheduler for GPU jobs, the training itself, progress tracking and logs, storage for models and adapters, evaluation and finally deployment. The hard parts are reliability, fair sharing of expensive GPUs, keeping different users' data separate and reproducing results.

**NVIDIA NeMo Customizer** is a microservice in the NVIDIA NeMo family that lets applications launch and manage fine-tuning jobs through an API, including LoRA-based customization. It is meant to work with related services for data, evaluation and serving, such as NVIDIA's NIM inference microservices. The supported models and methods change between releases, so rely on the documentation for the version you worked with.

If you are asked to design such a platform, walk through the life of one job from request to deployed model, and say what can fail at each step and how you would detect and recover from it.

## 16. Preference tuning: RLHF and DPO

SFT teaches the model to imitate good answers. Sometimes we want to teach which of several answers is better.

In **RLHF**, or Reinforcement Learning from Human Feedback, people compare answers. A **reward model** is trained to predict those preferences. The language model is then trained with reinforcement learning, often an algorithm called **PPO**, to earn higher reward, while a penalty keeps it from drifting too far from its starting behaviour.

**DPO**, or Direct Preference Optimization, is simpler. It trains directly on pairs of a preferred and a rejected answer, raising the likelihood of the first relative to the second, without a separate reward model or a reinforcement learning loop.

## 17. Distillation

In **knowledge distillation**, a large **teacher** model helps train a smaller **student** model. The student learns from the teacher's output probabilities or from the teacher's generated answers. The goal is to keep much of the quality at a much lower cost. This is different from quantization, which keeps the same model but stores its numbers with fewer bits.

## 18. Evaluating a fine-tuned model

A falling loss does not prove that the model is useful. Compare it with the baseline on a **test set** it has never seen.

Use measures that match the task. For classification, use accuracy, precision, recall and F1. For text generation, **BLEU** and **ROUGE** compare word overlap with a reference, and **BERTScore** compares meaning using embeddings, but none of them fully measures quality. **Perplexity** shows how well the model predicts text. LLM judges and human review assess helpfulness and correctness. Also check that old abilities and safety behaviour have not got worse, and read many actual outputs yourself.

## 19. Interview questions with answers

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

## 20. The whole idea in one paragraph

Fine-tuning takes a pre-trained model and adjusts it for a purpose. Because updating every weight is expensive, PEFT methods train only a few parameters. LoRA learns a small low-rank change on top of frozen weights, and QLoRA also stores those frozen weights in 4 bits. Success depends mostly on data, which can be generated synthetically if it is filtered carefully and covers the topics well, for example with the help of BERTopic. Stable training needs sensible settings and good debugging habits, and the final judgment must come from evaluation against a baseline on data the model has never seen.
