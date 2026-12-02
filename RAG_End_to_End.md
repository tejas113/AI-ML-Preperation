# RAG: End to End (in Simple English)

Read this like a story, from top to bottom. Each section starts where the previous one ended. After each section, stop and explain it aloud in your own words.

---

## 1. The problem RAG solves

A large language model learns from a huge amount of text, but that learning stops at a certain date. It does not know what happened afterwards. It has never seen your company's private documents. And when it does not know something, it may still produce a confident answer that is wrong, which we call **hallucination**.

One idea is to retrain or fine-tune the model whenever information changes. That is expensive, slow, and does not guarantee that the model will remember facts exactly. A simpler idea is to give the model the right information at the moment you ask the question. It is like an open-book exam. The student does not have to memorise everything, but must find the right page and read it properly.

This is **Retrieval-Augmented Generation**, or **RAG**. We first **retrieve** relevant text, then **augment** the prompt with it, and then let the model **generate** an answer. RAG gives fresher knowledge, access to private data, and the ability to show sources. It reduces hallucination, but it does not remove it.

## 2. RAG, fine-tuning, or just a long prompt?

These three solve different problems. **RAG** is the natural choice when the model needs knowledge, especially knowledge that is large, private or changes often. **Fine-tuning** is better when you want to change behaviour, such as a writing style, an output format or skill at a particular task. Many strong systems use both: a fine-tuned model that behaves well, supplied with facts by retrieval.

You might also ask why we do not simply paste all documents into a model with a very long context window. For a small set of documents, that can be the simplest and best solution. For a large collection it becomes costly and slow, the documents may not fit at all, and models can overlook details buried in the middle of a long input. RAG sends only what is likely to matter.

## 3. The big picture

A RAG system has two pipelines. The first is **indexing**, which happens before any user asks anything. Documents are collected, cleaned, cut into pieces, turned into vectors and stored. The second is the **query pipeline**, which runs for every question. The question is turned into a search, the most relevant pieces are found and ranked, they are placed in a prompt, and the model writes the answer.

```
Indexing:  documents → parse → chunk → embed → store in index

Query:     question → search the index → re-rank → build prompt → LLM → answer with sources
```

We will walk through both in order.

## 4. Loading and parsing documents

Real documents are messy. A PDF may contain two columns, tables, headers, page numbers and scanned images. The step that extracts clean text and structure is called **parsing**. Scanned pages need **OCR**, which reads text from images.

This step is often underrated. If a table is turned into a jumble of numbers, no clever model later on can recover it. Good parsing keeps headings, lists and tables intact, and it records **metadata** such as the file name, section, page, date and who is allowed to see the document. Metadata later lets us filter results and cite sources.

## 5. Chunking: cutting documents into pieces

We cannot usually treat a whole book as one searchable unit. So we split documents into **chunks**. Chunk size is a real trade-off. If chunks are too large, each one mixes many topics, its vector becomes blurry, and the prompt fills with irrelevant text. If chunks are too small, each one loses its context, and a sentence like "It increased by 12 percent" no longer says what "it" is.

The simplest method is **fixed-size chunking**, which cuts after a set number of tokens. It is easy but can split a sentence or idea in half. Adding **overlap**, where neighbouring chunks share some text, reduces this problem. **Recursive chunking** tries to cut at natural boundaries, first paragraphs, then sentences. **Structure-aware chunking** follows the document's own headings and sections. **Semantic chunking** starts a new chunk when the meaning changes noticeably.

There are also smarter arrangements. In **parent-document retrieval**, we search over small chunks, which match precisely, but give the model the larger section around the match, which provides context. In **sentence-window retrieval**, we find one sentence and return it with its neighbours. In **contextual retrieval**, a short description of where the chunk comes from is added to it before indexing.

There is no best chunk size for every case. The honest answer is to try a few options and measure which one retrieves better on your own questions.

## 6. Embeddings: turning meaning into numbers

An **embedding model** converts a piece of text into a vector, arranged so that texts with similar meaning lie close together. "How do I reset my password?" and "I forgot my login details" share few words, but their vectors should be near each other.

Closeness is usually measured with **cosine similarity**, which looks at the angle between two vectors, or with the **dot product**, which also depends on their length. If vectors are scaled to length one, the two give the same ranking.

Embedding models for search are commonly **bi-encoders**. The question and the document are encoded separately. This is very useful, because all document vectors can be computed once in advance, and only the question has to be encoded at query time. These models are often trained with **contrastive learning**, which pulls matching pairs together and pushes non-matching pairs apart.

Use the same embedding model for documents and questions. If you change the model, you must embed all the documents again. For a specialised field, a general model may struggle, and fine-tuning the embedding model on pairs from that field can help.

## 7. Vector databases and fast search

Now we have perhaps millions of vectors. Comparing the question with every one of them is called **exact** or **flat search**. It is accurate but slow at large scale. So we use **Approximate Nearest Neighbour**, or **ANN**, search, which gives up a little accuracy for a large gain in speed.

The most popular ANN method is **HNSW**, which stands for Hierarchical Navigable Small World. It builds a graph in which each vector is linked to some neighbours, arranged in layers. The top layer has few points and long jumps, like highways, and the lower layers have more points and short steps, like local streets. A search starts at the top, moves greedily toward the question, and goes down layer by layer. Its settings control how many links each point has and how widely it searches, trading accuracy against speed and memory. HNSW is fast and accurate but uses a lot of memory.

Another method is **IVF**, or inverted file index, which groups vectors into clusters and searches only the closest clusters. **Product quantization** compresses vectors into short codes, saving much memory at the cost of some precision. **FAISS** is a library that offers these methods. A **vector database**, such as Milvus, Qdrant, Weaviate, Pinecone, or pgvector inside Postgres, adds storage, metadata filtering, updates and scaling around such indexes.

## 8. Keyword search and hybrid search

Vector search understands meaning, but it can miss exact things such as a product code, an error number, a person's name or a rare technical term. Traditional **keyword search** is good at exactly these. Its standard scoring method is **BM25**. BM25 gives more weight to rare words, rewards a document that contains a query word more often but with diminishing returns, and adjusts for document length so that long documents do not win unfairly.

Vector search is often called **dense** retrieval and keyword search **sparse** retrieval. **Hybrid search** uses both and combines the results. Their scores are on different scales, so they cannot simply be added. A popular solution is **Reciprocal Rank Fusion**, or **RRF**, which looks only at the position of each document in each list.

```
RRF score of a document = sum over each result list of  1 / (k + rank)
```

Here k is a constant, often 60. A document that appears near the top of both lists gets a high combined score. Another approach is to normalise both scores and take a weighted sum.

## 9. Re-ranking: a second, more careful look

The first search must be fast, so it is somewhat rough. We therefore often use two stages. First retrieve a larger set, for example the top 50 chunks. Then use a **re-ranker** to score them more carefully and keep only the best few.

The re-ranker is usually a **cross-encoder**. Unlike a bi-encoder, it reads the question and a chunk **together**, so it can notice fine details about how they relate. This makes it more accurate, but nothing can be computed in advance, so it is too slow to run over millions of documents. That is why it only sees the shortlist. A middle design called **ColBERT** keeps a vector for every token and compares them at query time, which is known as **late interaction**.

A simple way to remember this: the first stage cares about not missing the right chunk, which is **recall**, and the second stage cares about putting the right chunks on top, which is **precision**.

## 10. Improving the question itself

Sometimes the problem is not the index but the question. Users write short or unclear queries, and follow-ups like "what about the second one?" make no sense without the earlier conversation. **Query rewriting** turns such input into a clear standalone question.

**Multi-query retrieval** creates several versions of the question, searches with each and merges the results. **Query decomposition** splits a complex question into smaller ones. **Step-back prompting** first asks a broader question to get background. **HyDE**, or Hypothetical Document Embeddings, asks the model to write an imagined answer and searches using that, because an answer often looks more like the target document than a question does. The imagined answer may contain wrong facts, but it is used only for searching.

**Routing** is another useful step, where the system decides which source or retrieval method suits the question. All these tricks add model calls, so they add delay and cost.

## 11. Building the prompt and generating the answer

The chosen chunks are placed into a prompt together with the question and clear instructions. Good instructions tell the model to answer using only the given context, to say that it does not know when the context is not enough, and to cite which chunk supports each point.

More context is not always better. Irrelevant chunks can distract the model, and long prompts cost more. It helps to remove duplicates, to consider placing the strongest evidence near the start or end, and sometimes to **compress** the context by keeping only the useful sentences. A low temperature is usually chosen for factual answers. Even then, the model can ignore or misread the context, which is why we need evaluation.

## 12. Advanced forms of RAG

The basic pipeline we have described is often called **naive RAG**. Adding query improvement, hybrid search and re-ranking gives **advanced RAG**. Arranging these as separate parts that can be swapped and combined is called **modular RAG**.

In **agentic RAG**, the model decides how to retrieve. It may choose a source, search several times, check whether the evidence is enough and try again. This handles complex questions better but is slower, costlier and harder to predict. Two research ideas are worth knowing. **Corrective RAG** grades the retrieved documents and takes corrective action, such as another search, when they are weak. **Self-RAG** trains the model to decide when to retrieve and to judge its own output.

**GraphRAG** builds a **knowledge graph** of entities and their relationships from the documents. It helps with questions that connect facts across many documents, or that ask about themes across a whole collection. Building the graph can be expensive.

**Vectorless RAG** retrieves without embeddings. One approach keeps the document's structure as a tree, like a table of contents with summaries, and lets an LLM reason about which sections to open. This keeps natural sections together and makes the path of retrieval easy to explain, but it needs LLM calls during search and is harder to scale to very large collections. Keyword search and database queries are also ways to retrieve without vectors.

A **deterministic rule-based retriever** uses fixed logic, for example: if the text contains a citation, always fetch the citation rule. It is predictable, cheap and easy to audit, but it covers only cases someone has written rules for. In practice, a strong design often combines rules for strict requirements, hybrid search for open questions, and structured navigation for long organised documents, with a router choosing between them.

**Multimodal RAG** extends the idea to images, charts and audio.

## 13. Evaluation: the most important skill

A RAG system can fail in two places. The **retriever** may not bring the right information, or the **generator** may not use it properly. So we evaluate the two parts separately, and then the whole system.

For retrieval, if we know which chunks are correct for each test question, we can use classic measures. **Recall at k** is the share of all relevant chunks that appear in the top k results. **Precision at k** is the share of the top k results that are relevant. **Hit rate** asks whether at least one relevant chunk appeared. **Mean Reciprocal Rank** looks at how high the first relevant result is, giving 1 for first place and one half for second. **NDCG** rewards placing more relevant results higher, and works with graded relevance.

For generated answers, three questions form what is often called the **RAG triad**. Is the retrieved context relevant to the question? This is **context relevancy**. Is the answer supported by that context? This is **faithfulness**, also called groundedness. Does the answer actually address the question? This is **answer relevancy**.

Notice that faithfulness is not the same as correctness. If a retrieved document is wrong, an answer can be perfectly faithful to it and still be false.

## 14. How the popular metrics are computed

**RAGAS** is a library for evaluating RAG. For **faithfulness**, it uses an LLM to break the answer into individual claims, then checks whether each claim can be inferred from the context.

```
faithfulness = claims supported by the context / total claims in the answer
```

For example, if an answer makes four claims and the context supports three, faithfulness is 0.75.

For **answer relevancy**, RAGAS generates questions that the given answer would be a reply to, and measures how similar their embeddings are to the original question. If the answer wanders off, the generated questions will not resemble the real one. This score does not check whether the answer is true.

**Context precision** checks whether the relevant chunks are ranked above the irrelevant ones. **Context recall** takes a reference answer and checks how much of it can be supported by the retrieved context. Definitions and names change across library versions, so check the documentation of the version you use.

**DeepEval** is another evaluation framework. It offers similar RAG metrics, usually returns a reason along with each score, and is designed to work like software testing, so that quality checks can run automatically when the system changes.

**G-Eval** is a method for using an LLM to score output against criteria written in plain language, such as coherence or tone. The model is first asked to turn the criteria into evaluation steps, using **chain-of-thought** reasoning, and then to follow those steps and give a score. In the original method, the probabilities of the different score tokens are used to compute a weighted score, which is finer than picking a single number.

## 15. LLM-as-a-judge, and how far to trust it

Human evaluation is reliable but slow and costly. **LLM-as-a-judge** asks a model to do the grading. It scales well, but the judge can be wrong.

Judges have known biases. With two answers to compare, they may favour the one shown first, which is **position bias**. They may prefer longer answers, which is **verbosity bias**. They may favour text written in their own style, which is **self-preference bias**. Their scores can also vary between runs.

To make a judge dependable, give it a clear scoring guide with examples, ask for one criterion at a time, keep the temperature low, and swap the order when comparing two answers. Most importantly, **compare the judge with human labels** on a sample. Measure agreement, for example with accuracy or **Cohen's kappa**, which accounts for agreement that would happen by chance. Fix the judge prompt where it disagrees, and repeat this check whenever the judge model changes.

You also need a good **test set**, often called a golden dataset, with questions, expected answers and, if possible, the correct source chunks. It can start with synthetic questions generated from the documents, reviewed by people, and then grow with real user questions and real failures.

## 16. When things go wrong: how to debug

Suppose a user gets a wrong answer. Do not start by changing the prompt. Follow the pipeline. First ask whether the correct information exists in your documents at all. Then check whether parsing preserved it and whether chunking kept it together. Then check whether retrieval found it. If it was not in the larger candidate set, look at the embedding model, add keyword search or rewrite the query. If it was found but ranked too low, improve re-ranking. If it reached the prompt and the answer is still wrong, the problem lies in generation, so look at the instructions, the amount of noise in the context, or the model itself.

This step-by-step habit impresses interviewers more than naming many techniques.

## 17. RAG in production

**Latency** comes from query processing, search, re-ranking and generation, and generation is often the largest part. We can run independent searches in parallel, limit the number of chunks, stream the answer and use smaller models for simple steps. **Caching** helps with repeated work. A **semantic cache** reuses answers for questions with similar meaning, but a careless threshold can return the answer to a different question.

Documents change, so the index must be **kept fresh**. Updated and deleted documents should be reflected, ideally without rebuilding everything.

**Access control** is essential. A user must never receive information they are not allowed to see, so permissions should be applied as filters during retrieval, not left to the model. **Prompt injection** is another risk, where a document contains hidden instructions. Treat retrieved text as data, limit what the system can do, and check outputs.

Finally, **monitor** the live system: delay, cost, how often it says it does not know, user feedback, and quality scores on a sample of real traffic.

## 18. A system design example

Imagine the interviewer says, "Design a question-answering system over a company's internal documents." Begin by asking questions. How many documents are there, how often do they change, who may see what, how fast must answers be, and how costly is a wrong answer?

Then describe indexing: parse the documents, chunk them along their structure, attach metadata and permissions, embed them and store them in both a vector index and a keyword index. Next describe the query path: rewrite the question if needed, apply permission filters, run hybrid search, fuse the results, re-rank, build the prompt with citations and generate, and refuse politely when the evidence is weak. Then explain how you would measure it, with retrieval metrics, faithfulness and relevancy scores, a golden dataset and user feedback. Finish with scaling, freshness, security and the trade-offs you made. Start simple, and add complexity only where measurement shows a need.

## 19. Working through the retrieval numbers

Suppose that for one question there are two relevant chunks in the whole collection. The system returns three results: the first is irrelevant, and the second and third are relevant. Precision at 3 is two out of three, about 0.67. Recall at 3 is two out of two, which is 1. The reciprocal rank is one half, because the first relevant result is in second place. Mean Reciprocal Rank is the average of this value over many questions.

**NDCG** needs one more step. **DCG** adds up the relevance of each result, divided by the logarithm, base 2, of its position plus one. Our results give 0 for the first, 1 divided by about 1.585 for the second, which is 0.63, and 1 divided by 2 for the third, which is 0.50. DCG is about 1.13. The **ideal** order would place the two relevant chunks first, giving 1 plus 0.63, or 1.63. NDCG is 1.13 divided by 1.63, about 0.69. All the relevant chunks were found, but not at the top.

Now let us see **reciprocal rank fusion** with k equal to 60. Document A is first in keyword search and fifth in vector search, so it scores 1/61 plus 1/65, about 0.0318. Document B is third in both, scoring 2/63, also about 0.0317. Document C is first in only one list, scoring about 0.0164. Appearing well in both lists beats appearing at the top of only one.

## 20. Judging and tuning the embedding model

Public leaderboards such as **MTEB** compare embedding models, but your own data is what counts. Build a set of real questions with their correct chunks and compare recall for a few models. Also consider the vector size, since larger vectors need more storage and slower search, as well as language support, maximum input length, cost and whether data may leave your system. Some models are trained so that the vector can be shortened with little loss, an idea called **Matryoshka embeddings**. Some also expect a special prefix that marks text as a query or a document.

If you fine-tune an embedding model, you need pairs of questions and matching chunks. The most useful training signal comes from **hard negatives**, which are chunks that look relevant but are not. Be careful that a supposed negative is not actually a correct answer.

In HNSW, three settings are worth naming. **M** is the number of links per point. **efConstruction** controls how carefully the graph is built. **efSearch** controls how widely each query searches. Raising them usually improves recall at the cost of memory or time. Strict metadata filters can also hurt approximate search, so test filtered queries specifically.

## 21. Conversations and structured data

In a chat, the user may ask, "How much leave do I get?" and then "And during the first year?" The second question is meaningless alone. The system should use the history to rewrite it into "How much leave do I get during the first year?" before searching. It should also recognise messages such as "thank you" that need no retrieval at all.

Not all knowledge lives in documents. For questions such as "What were total sales last month?", the right tool is a database. In **text-to-SQL**, the model is given the table descriptions and writes a query, which is checked and run with read-only permission. Retrieving text chunks and asking a model to add up numbers is a poor substitute. A router can send each question to documents, a database or both.

## 22. A debugging story

Imagine users report that answers about a refund policy are wrong. You read the traces and see that the retrieved chunks come from last year's policy. The model was faithful to what it received, so the faithfulness score looked healthy. The real cause is in indexing: the old document was never removed. The fix is to handle updates and deletions properly, store effective dates as metadata, filter out expired versions and add such questions to the test set. This story is a good illustration of why high faithfulness does not prove a correct answer.

## 23. Interview questions with answers

Say your own answer aloud before reading each one.

**What is RAG and why use it?** It retrieves relevant information and gives it to a language model before it answers. It provides fresh and private knowledge, allows citations and reduces hallucination without retraining.

**RAG or fine-tuning?** RAG for knowledge that changes or must be cited. Fine-tuning for behaviour, style or task skill. They can be combined.

**How do you choose a chunk size?** It depends on the documents and questions. Small chunks match precisely but lose context, large ones keep context but add noise. I test several settings and compare retrieval metrics.

**Why hybrid search?** Dense search captures meaning, while keyword search captures exact terms and rare words. Combining them, for example with reciprocal rank fusion, covers both.

**Bi-encoder or cross-encoder?** A bi-encoder encodes question and document separately, so it is fast and suits first-stage search. A cross-encoder reads them together, so it is more accurate but slower and suits re-ranking.

**How does HNSW work?** It searches a layered neighbourhood graph, taking long jumps in the upper layers and fine steps in the lower ones. It is fast and accurate but memory hungry.

**How is faithfulness measured?** The answer is broken into claims, each claim is checked against the retrieved context, and the score is the share of supported claims.

**How do you know your LLM judge is reliable?** I compare its scores with human labels on a sample, measure agreement, check for biases and repeat the check after any change.

**The context is correct but the answer is wrong. What do you do?** The problem is on the generation side. I check the instructions, remove noisy chunks, look at ordering and length, and consider a stronger model.

**Faithfulness is high but users complain. Why?** The answer may be faithful to outdated or wrong documents, may not address the real question, or may be incomplete because retrieval missed something.

**Does a long context window make RAG unnecessary?** Not for large or changing collections. Cost, delay, access control and the chance of overlooking details still make retrieval valuable.

**When would you not use agentic RAG?** When questions are simple and one search is enough. The extra calls add cost, delay and unpredictability.

## 24. The whole idea in one paragraph

A language model cannot know everything, so RAG lets it look things up. Documents are parsed, cut into chunks, embedded and indexed in advance. For each question, the system searches by meaning and by keywords, re-ranks the results, places the best evidence in a prompt and asks the model to answer from it. Advanced designs add smarter queries, graphs, structure-based or rule-based retrieval, and agents that decide how to search. The quality of the whole system depends on measuring retrieval and generation separately, trusting automatic judges only after checking them against people, and fixing the exact stage that fails.
