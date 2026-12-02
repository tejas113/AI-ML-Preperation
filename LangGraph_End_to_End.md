# LangGraph: End to End (in Simple English)

Read this like a story, from top to bottom. Each section starts where the previous one ended. After each section, stop and explain it aloud in your own words.

LangGraph changes between versions, so confirm exact names and default settings in the official documentation for the version you use.

---

## 1. Starting point: what an LLM cannot do alone

A large language model takes text as input and gives text as output. That is powerful, but limited. By itself it cannot search your database, call an API, or send an email. It also does not remember your earlier conversation unless that conversation is sent to it again. So when we build real applications, we put code around the model.

The simplest kind of code is a **chain**. In a chain, the steps are fixed and run one after another: take the question, search for documents, put them into a prompt, call the model, return the answer. Chains work well when you know the exact steps in advance.

Real problems are often not that straight. Suppose the search returns poor documents. A good system should notice this, rewrite the question, and search again. That means it needs to make a **decision** and to **loop back**. A fixed straight line cannot do this cleanly.

## 2. What is an agent?

An **agent** is a system in which the LLM helps decide what happens next. Instead of you writing every step, you give the model a goal and a set of **tools**, which are functions it is allowed to request. The model looks at the situation and chooses a tool. Your code runs that tool and gives the result back. The model looks again and either chooses another tool or gives the final answer.

It is important to understand that the model does not run anything itself. It only produces a structured request, such as "call the weather tool with city equal to Bangalore". Your program does the actual work. This is called **tool calling** or **function calling**.

The most common agent pattern is **ReAct**, short for "reasoning and acting". The model reasons about what it needs, acts by calling a tool, observes the result, and repeats until it can answer.

An agent gives you flexibility, but it also brings risk. It can pick the wrong tool, loop forever, or spend a lot of money. So in production we usually do not want complete freedom. We want **controlled freedom**, where the developer decides the overall paths and the model makes decisions only at certain points. This is the gap LangGraph fills.

## 3. What is LangGraph?

**LangGraph** is a framework from the LangChain team for building stateful LLM applications and agents as a **graph**. A graph here simply means a set of steps connected by arrows, like a flowchart. Unlike a straight chain, a graph can branch, run steps in parallel, and go back to an earlier step.

LangChain mainly gives you building blocks such as model connections, prompts, tools and retrievers. LangGraph focuses on **orchestration**, which means controlling what runs, in which order, and what is remembered along the way. You can use LangGraph with or without LangChain.

Everything in LangGraph rests on three ideas. **State** is the shared information. **Nodes** are the workers that read and update that information. **Edges** decide which worker goes next.

A helpful picture is a team working around one whiteboard. The whiteboard is the state. Each team member is a node. They read the board, do their job, and write something new on it. The edges are the rules that say who goes next.

## 4. State: the shared whiteboard

The **state** is a data structure that you define before building the graph. It lists the pieces of information your application will carry, for example the user's question, the retrieved documents, the number of retries, and the final answer. In Python it is usually written as a `TypedDict` or a Pydantic model.

A node does not need to return the whole state. It returns only the parts it wants to change. If a retrieval node returns only the documents, the question and the other fields stay as they were.

This raises a question: when a node returns a new value for a field, should it replace the old value or be combined with it? This is decided by a **reducer**. A reducer is a small rule attached to a field that says how to merge an update. If you give no reducer, the new value replaces the old one. That suits a field such as the final answer. For a conversation history you want new messages to be added to the list, not to wipe it out. LangGraph provides a reducer called `add_messages` for this. It appends new messages, and if a message has the same ID as an existing one, it updates that message instead. There is also a ready-made state called `MessagesState` that already contains a message list with this reducer.

Reducers become especially important when several nodes run at the same time and write to the same field. Without a reducer, LangGraph cannot know which value should win, so it raises an error. With a reducer that adds to a list, both results are kept.

## 5. Nodes: the workers

A **node** is just a function. It receives the current state, does some work, and returns an update. The work can be anything: calling an LLM, searching a vector database, running a calculation, checking a rule, or calling an external service. Not every node needs to use a model. In fact, good designs use ordinary code wherever the task is predictable, because ordinary code is cheaper, faster and easier to test.

It is a good habit to give each node one clear job. A node called "retrieve" should retrieve, and a node called "grade documents" should only judge them. Small focused nodes make it easy to find where something went wrong.

## 6. Edges: deciding what comes next

An **edge** connects one node to another. A **normal edge** is fixed: after node A, always go to node B. There are two special points called `START` and `END`. `START` shows where execution begins, and reaching `END` means that path is finished.

A **conditional edge** is where the graph becomes intelligent. After a node finishes, a routing function looks at the state and chooses the next node. For example, after grading documents, the router can say: if the documents are relevant, go to "generate"; otherwise go to "rewrite question". The routing function can be a simple rule, or it can rely on a decision that an LLM wrote into the state.

Because an edge can point back to an earlier node, you get **loops**. The rewrite node can lead back to retrieval, and the cycle continues until the documents are good enough. Every loop needs a way to stop. Usually you keep a retry counter in the state and exit after a few attempts. As a safety net, LangGraph also has a **recursion limit** that stops a run after too many steps and raises an error.

There is also an object called **Command**. It lets a node update the state and choose the next node in one return value. This is handy when the decision and the update naturally belong together, such as when one agent hands work over to another.

## 7. Building and running a graph

Building a graph follows a natural order. First you define the state. Then you create a `StateGraph` using that state. Next you add your nodes, then connect them with edges. Finally you call **compile**. Compiling checks the structure and turns your description into a runnable application. After that you call `invoke` with an initial input, and you get back the final state.

Behind the scenes, execution happens in rounds called **super-steps**, an idea borrowed from a graph processing system named Pregel. In each super-step, all nodes that are ready run, possibly in parallel. Their updates are then merged into the state using the reducers, and the next round begins. The graph stops when no node is left to run.

## 8. A complete example: self-correcting RAG

Let us join everything. RAG, or Retrieval-Augmented Generation, means fetching relevant documents and giving them to the model so that its answer is grounded in them.

The state holds the question, the documents, a retry count and the answer. The graph begins at `START` and goes to a retrieve node, which searches the vector database and writes the documents into the state. A grading node then asks an LLM whether those documents actually help answer the question. Now a conditional edge makes the choice. If the documents are good, we move to the generate node, which writes the answer, and then to `END`. If they are poor and we have retries left, we go to a rewrite node that improves the question and increases the retry count, and then we return to retrieval. If the retries are used up, we go to a node that honestly says it could not find enough information.

Notice what the graph gives us. The model makes judgments, such as whether a document is relevant. The developer controls the structure, such as the maximum number of retries and the fallback. This balance is the main reason people use LangGraph.

## 9. Common workflow patterns

It helps to know a few standard shapes, because most systems are combinations of them.

In **prompt chaining**, one step's output becomes the next step's input, for example writing an outline and then writing the article from it. In **routing**, a first step classifies the request and sends it down the matching path, so a billing question and a technical question are handled differently. In **parallelization**, several independent tasks run at the same time and a later node combines their results, which saves time.

In the **orchestrator-worker** pattern, one node breaks a big task into smaller ones and gives them to workers. The number of tasks is often unknown until the program runs. LangGraph handles this with the **Send** feature, which creates a separate worker run for each item, each with its own input. The results are then merged through a reducer. This is often called map-reduce.

In the **evaluator-optimizer** pattern, one step produces a draft and another judges it. If the draft is not good enough, the feedback goes back and the draft is improved. A closely related idea is **reflection**, where a model reviews its own work. In **plan-and-execute**, the model first writes a plan and then carries out its steps, changing the plan if something unexpected happens.

## 10. Tools and the agent loop

To build a tool-using agent, you describe each tool with a name, a clear explanation and the inputs it expects. These descriptions matter a great deal, because the model chooses tools by reading them.

The agent graph is small. A model node calls the LLM. If the reply asks for a tool, a conditional edge sends execution to a tool node, which runs the function and adds the result to the messages. Execution then returns to the model node. If the reply contains no tool request, the graph ends. LangGraph provides a prebuilt `ToolNode` and a routing helper called `tools_condition` for this. There are also ready-made agent constructors in the LangChain libraries, but you should understand the loop underneath, since interviewers care about that more than the shortcut.

You may also hear about **MCP**, the Model Context Protocol. It is an open standard for connecting models to tools and data sources, so that a tool written once can be used by many applications. It is not part of the graph idea itself, but LangGraph agents can use MCP tools.

## 11. Persistence: remembering where we are

So far, the state disappears when the run ends. A **checkpointer** changes that. It saves a snapshot of the state, called a **checkpoint**, as the graph progresses through its super-steps. Each conversation or job is identified by a **thread ID**. If you run the graph again with the same thread ID, it continues with the saved state.

For experiments you can keep checkpoints in memory, but they vanish when the program stops. For real applications you store them in a database such as SQLite or Postgres.

Persistence gives you several useful abilities. A chatbot can remember earlier turns. A long job that fails halfway can resume from the last saved point without starting over. You can inspect the history of a run to debug it, and you can even go back to an earlier checkpoint and try a different path, which is often called **time travel**.

## 12. Memory: short term and long term

**Short-term memory** is what the agent knows within one thread, mainly the messages in the state, saved by the checkpointer. Because models have a limited context window, and long histories cost more, you cannot keep adding messages forever. Common solutions are to keep only the most recent messages, to summarize older ones, or to remove what is no longer needed.

**Long-term memory** is information that should survive across different conversations, such as a user's preferred language or favorite topics. LangGraph provides a **store** for this. Data is organized under namespaces, often based on the user ID, and it can optionally be searched by meaning.

A simple way to remember the difference is that the checkpointer remembers **this conversation**, while the store remembers **this user** or this application.

## 13. Human in the loop

Some actions are too important to leave entirely to a model, such as sending money, deleting records or publishing content. LangGraph lets a graph pause and wait for a person. Inside a node you call **interrupt** with the information the person should review. The run stops and the state is saved. Later, perhaps minutes or days later, your application resumes the same thread by sending a **Command** with the person's answer, and the graph continues.

This only works with a checkpointer, because the state must be saved during the wait. There is also one detail that is a favorite source of bugs. When the graph resumes, the interrupted node **runs again from its beginning**. If that node sent an email before reaching the interrupt, the email may be sent twice. So you should place such actions after the interrupt or in a separate node, or make them **idempotent**, which means that repeating them causes no extra effect.

## 14. Streaming

LLM applications can be slow, and users dislike staring at an empty screen. LangGraph can **stream** progress while the graph runs. You can receive the full state after each step, only the changes made by each node, the model's tokens as they are generated, or custom messages such as "searching documents". Showing progress does not make the work finish sooner, but it makes the application feel much more responsive.

## 15. Subgraphs and multi-agent systems

A graph can be used as a node inside a bigger graph. This is called a **subgraph**. It helps you organize large systems, reuse parts, and let different people work on different pieces.

This leads naturally to **multi-agent systems**. When one agent has too many tools and too many instructions, it gets confused. Splitting the work into specialized agents, each with a focused prompt and a few tools, often works better.

The most popular design is the **supervisor** pattern. One supervisor agent receives the request, decides which specialist should handle it, collects the result and decides what to do next. In a **network** or **swarm** style, agents can hand work directly to one another. In a **hierarchical** design, supervisors manage teams that have their own supervisors. Passing control from one agent to another is called a **handoff**.

Do not use many agents just because it sounds advanced. Every extra agent adds model calls, delay, cost and new ways to fail. A good answer in an interview is: "I would start with a single agent or a fixed workflow, and split into multiple agents only when there is a clear reason."

## 16. Making it reliable in production

The first concern is **failure**. APIs time out and models return badly formed output. LangGraph lets you attach a **retry policy** to a node. You should also validate model output against a schema, which is often called **structured output**, and provide a fallback path when retries fail.

The second concern is **endless loops and cost**. Keep counters in the state, set sensible limits, and use smaller cheaper models for easy jobs such as routing.

The third is **observability**, meaning the ability to see what happened inside a run. Tools such as LangSmith record each step, its inputs and outputs, time taken and token use. Without such traces, debugging an agent is mostly guesswork.

The fourth is **evaluation**. You should test the final answer, and also the path the agent took, for example whether it picked the right tool. A fixed set of test cases helps you notice when a change makes things worse.

The fifth is **safety**. Text coming from documents or websites may contain instructions that try to take control of your agent. This is called **prompt injection**. Treat retrieved content as data and not as commands, give tools only the permissions they need, and require human approval for risky actions.

## 17. Problems you are likely to meet while building

These difficulties are common.

A state field may get overwritten unexpectedly because no reducer was set, or a list may keep growing because a reducer appends when you meant to replace. Parallel nodes writing to one field can raise an update error until you add a reducer. A loop may hit the recursion limit because its exit condition never becomes true. The LLM may return a routing word slightly different from what your router expects, which structured output helps prevent. Long conversations may exceed the context window. An in-memory checkpointer may lose everything after a server restart. And slow responses often come from making several model calls one after another when some could run in parallel or be replaced by plain code.

## 18. When not to use LangGraph

If your task is a single model call, or a short fixed sequence, plain code is simpler and easier to maintain. LangGraph becomes worthwhile when you need branching, loops, saved state, human approval, resuming after failure, or coordination between several agents. Other frameworks exist, such as Google's Agent Development Kit, CrewAI, AutoGen and LlamaIndex Workflows. At Google it is sensible to know that the Agent Development Kit exists. The ideas of state, tools, control flow and memory carry over between all of them.

## 19. Parallel branches in more detail

When one node has edges to several nodes, those nodes run in the same super-step. This is called **fan-out**. A later node that collects their results is called **fan-in**. Suppose we search a document index and a web source at the same time, and then combine the results. Both search nodes write to a list of documents, so that field needs a reducer that joins lists.

You should not rely on the order in which parallel results arrive. If order matters, store a score or position with each result and sort afterwards. Branches of unequal length also need care, so that the combining node does not run before all the work it needs is ready. LangGraph lets you make a node wait for a group of nodes. If one parallel branch fails, think about whether the whole step should fail or whether the node should record the error and let the others continue.

## 20. Designing a good state

State design shapes the whole application. Keep only what later steps need. Large objects make every checkpoint bigger and slower, so it is often better to store a large file elsewhere and keep a reference in the state. Give fields clear names and types. Keep a retry counter and an error field if the graph has loops or fallbacks.

LangGraph also allows the graph's **input** and **output** to have their own smaller schemas, so callers do not see internal working fields. Nodes may use **private** fields that are only for communication between a few steps. Separately, **runtime context** or configuration carries values that should not change during a run, such as a user identifier or the chosen model.

## 21. Deploying and testing

A compiled graph is ordinary application code, so it can be served behind a web API. In production you need a database-backed checkpointer, because several server copies must be able to reach the same thread. You must decide what happens if two requests arrive for one thread at once. Long runs should happen as background jobs, with the user able to see progress. LangChain also offers a hosted platform for deploying graphs.

Be careful when you change a graph while old threads are still paused. Saved state may not match the new fields or node names, so make changes compatible or let old runs finish first.

For testing, begin with each node alone, giving it a small state and checking the update it returns. Test routing functions with every case. Then test whole paths using a fake model with fixed replies, so that tests are quick and repeatable. Finally, run evaluations with the real model on a set of realistic examples.

LangGraph also has a **Functional API**, which lets you add persistence and pausing to ordinary Python functions without drawing an explicit graph. It is enough to know that both styles run on the same underlying engine.

## 22. A supervisor example

Imagine an assistant for a travel company. The supervisor reads the request, "Find me a flight and tell me if I need a visa." It hands the first part to a flight agent that has search tools, and the second to a documents agent that uses retrieval over visa rules. Each returns its result to the supervisor, which checks that both parts are answered and writes the reply.

In the state we would keep the messages, the results from each specialist and a counter of handoffs, so that two agents cannot pass a task back and forth forever. A booking action would pause for the user's approval. If the interviewer asks why you did not use one agent, explain what separation gives here: smaller tool lists, focused instructions and different permissions. If those benefits are small, say that one agent would do.

## 23. Interview questions with answers

**What is LangGraph and why use it?** It is a framework for building stateful LLM workflows and agents as graphs. I use it when I need branching, loops, persistence or human approval, while keeping control over how the application behaves.

**How is LangGraph different from a LangChain chain?** A chain mostly runs fixed steps in one direction. LangGraph allows cycles and conditional paths over a shared state, and it can save and resume that state.

**What are state, nodes and edges?** State is the shared data. Nodes are functions that read it and return updates. Edges decide which node runs next.

**What is a reducer?** It is the rule for merging an update into a state field. Without one the value is replaced. With one, such as appending messages, values are combined. This matters when parallel nodes write to the same field.

**How do you prevent infinite loops?** I keep a counter in the state, define a clear exit condition and fallback, and rely on the recursion limit only as a last safety net.

**What is the difference between a checkpointer and a store?** A checkpointer saves the state of a thread, giving short-term memory and the ability to resume. A store keeps information across threads, such as user preferences.

**How does human in the loop work?** A node calls interrupt, the state is saved, and the run pauses. The application later resumes the thread with the human's input. The node restarts from its beginning, so side effects must be handled carefully.

**When would you choose multiple agents?** When one agent has too many responsibilities or tools and its quality drops. I weigh that against the extra cost, delay and complexity.

**How would you debug a wrong answer from an agent?** I would read the trace step by step, find the first node where the state became wrong, check its input, prompt and tool result, fix that part, and add the case to my evaluation set.

## 24. The whole idea in one paragraph

An LLM by itself only produces text. To make it useful, we connect it to tools, data and control logic. LangGraph lets us draw that logic as a graph in which a shared state flows between nodes, and edges decide what happens next, including branches and loops. Checkpoints let the system remember, pause for people and recover from failure. Stores keep long-term knowledge, and subgraphs allow several agents to cooperate. The skill is not in making everything agentic, but in giving the model freedom only where it is useful and keeping everything else predictable.
