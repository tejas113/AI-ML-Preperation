# Deep Agents: End to End (in Simple English)

Read this like a story, from top to bottom. It builds on the Agentic AI and LangGraph files. The library details change quickly, so check the current official documentation before relying on exact names or default settings.

---

## 1. The problem with a simple agent

The basic agent is a loop. The model chooses a tool, the tool runs, the result goes back to the model, and this repeats until the task is done. For short tasks, such as checking the weather or looking up an order, this works well. Such an agent is sometimes called **shallow**.

Now give it a long task, such as "research this topic and write a detailed report" or "find and fix this bug in a large code base". Trouble appears. The agent forgets the overall goal after many steps. Tool results pile up until the context is crowded with old search pages and long files. It has no clear plan, so it repeats work or skips parts. And one single context has to hold every detail of every side task.

**Deep agents** are a way of designing agents so that they can handle such long, complex tasks. The name became popular through LangChain, which studied what systems such as coding agents and deep research tools have in common. The word "deep" here has nothing special to do with deep learning. It means the agent can work deeply on a task over many steps.

## 2. The main ideas

A deep agent still uses the same basic loop. What changes is what surrounds it. Four ideas matter most: a **detailed system prompt**, a **planning tool**, a **file system** for keeping information outside the context, and **subagents** for delegating work. Around these come context management, long-term memory and human approval.

The surrounding setup is often called an **agent harness**. The model is the engine, and the harness is everything that helps it drive: tools, planning, memory and controls.

## 3. The detailed system prompt

A deep agent usually has long and careful instructions. They explain how to approach tasks, when to plan, how to use each tool, when to delegate, how to check work and when to stop, often with examples. A two-line prompt cannot guide behaviour over a hundred steps. The cost is that long prompts take space in the context and must be tested and maintained like code.

## 4. Planning with a to-do list

The agent is given a tool for writing a **to-do list**. In LangChain's Deep Agents it is called `write_todos`. The agent breaks the task into items, marks them as pending, in progress or completed, and updates the list as it learns more.

The tool does very little by itself. Its value is that it makes the model write down its plan and keeps that plan visible in recent context. It is like a person keeping a checklist during a long job. It also lets a user see progress.

## 5. The file system

Instead of keeping everything in the conversation, the agent can **write information into files** and read it back when needed. It typically has tools to list files, read them, write them, edit them and search them.

Suppose a search returns twenty pages of text. A shallow agent keeps all of it in the context. A deep agent saves it to a file, keeps only a short note and the file name, and later reads just the part it needs. The context stays small, and nothing is lost.

These files need not be real files on a disk. In the Deep Agents library, the storage behind them is called a **backend**. It can be the agent's own state, which lasts only for that thread, the real local disk, a persistent store that survives across threads, or a combination in which different folders go to different places. **Permissions** can restrict which paths the agent may read or change. Giving an agent access to a real disk or a shell is powerful and risky, so a sandbox is advisable.

## 6. Subagents

A **subagent** is a helper that the main agent creates or calls for one particular task. It starts with its **own clean context**, does the work, perhaps through many tool calls, and returns only a short final result.

This is called **context isolation**. If the main agent asks a subagent to investigate a question, the twenty searches stay inside the subagent, and the main agent receives only the conclusion. Subagents can also be specialised, with their own instructions, tools and even a different model. Several independent subtasks can run in parallel.

There are costs. A subagent knows only what it is told, so the task description must be complete. Its short report may leave out something important. And every subagent adds model calls, time and money.

## 7. Managing context over long runs

Even with files and subagents, the history grows. Two common techniques help. **Summarization** replaces older parts of the conversation with a shorter summary when the context nears its limit. **Offloading** moves large tool results or inputs into files and leaves a reference behind. Summaries can lose details, so important facts, such as the goal, decisions and constraints, are best written to files or kept in the plan.

## 8. Memory and skills

For knowledge that should last across conversations, such as user preferences or lessons learned, the agent can use **long-term memory**, often arranged as files in a persistent store.

**Skills** are packaged instructions, sometimes with scripts and examples, for particular kinds of task. The agent first sees only a short description of each skill and loads the full content when it is relevant. This is called **progressive disclosure**, and it gives the agent many abilities without filling the context.

## 9. How it is built: LangChain, LangGraph and Deep Agents

It helps to see three layers. **LangGraph** is the runtime underneath, providing state, graphs, checkpoints, streaming and pausing for people. **LangChain** provides model and tool abstractions and a basic agent loop that can be extended with **middleware**, which is code that plugs into the loop to add tools or change what happens around model and tool calls. **Deep Agents** is the harness on top, which puts together planning, a file system, subagents and context management.

In Python, the library is called `deepagents`, and its main entry point is `create_deep_agent`. You give it a model, your tools and instructions, and you can configure subagents, the backend, memory, middleware and which actions need approval. The result runs as a LangGraph graph, so LangGraph features such as checkpointing and streaming apply.

A simple way to choose is this. Use LangGraph when you want to control the exact flow. Use a plain LangChain agent for a modest tool-using assistant. Use a deep agent when the task is long, open-ended and needs planning and large amounts of information.

## 10. An example: a research agent

A user asks for a report comparing three database technologies. The main agent first saves the request to a file and writes a to-do list: understand the needs, research each database, compare them, write the report and check it. It gives each database to a separate research subagent. Each one searches, reads, saves its notes to a file and returns a brief summary. The main agent marks those items complete, reads the notes it needs, writes a draft, and perhaps asks a critic subagent to check claims against sources. It corrects the problems and delivers the report. Throughout, the main context holds the plan and short summaries, not hundreds of pages.

## 11. Risks and reliability

A deep agent runs longer and does more, so mistakes can grow. It may spend a great deal of money, loop on a problem, or build later work on an early wrong assumption. It may mark an item complete without really finishing it. Subagents may duplicate each other or write conflicting changes to the same file.

Protect against this with limits on steps, time and cost, checks that verify real results such as running tests, approval before risky actions, narrow permissions, sandboxes for code, and checkpoints so work can resume. Remember **prompt injection**: text found during research may contain instructions meant to hijack the agent, and it may be saved into files or memory where it affects later runs.

## 12. Evaluating a deep agent

Check whether the final result is correct and complete. Also study the path: was the plan sensible, were tasks delegated well, was important information lost during summarization, and how many steps and tokens were used? Because runs differ, repeat each test several times. Traces are essential, since a long run is impossible to understand from the final answer alone. Compare against a simpler agent as a baseline, to show that the extra machinery is worth its cost.

## 13. Why long contexts go wrong

It is worth understanding the problem more deeply, because it justifies the whole design. As a context grows, several things can happen. **Context distraction** is when the model pays too much attention to its long history and keeps repeating earlier actions instead of finding a new step. **Context confusion** is when irrelevant material, such as too many tool descriptions, leads to poor choices. **Context clash** is when two pieces of information in the context disagree, for example an early wrong guess and a later correct result. **Context poisoning** is when a false statement enters the context and is then treated as fact in every later step.

These names are informal, but they give you a useful way to talk. The remedies fall into four actions. **Write** information outside the context, into files or memory. **Select** only what is relevant and bring it back. **Compress** by summarizing or trimming. **Isolate** by giving separate tasks to separate contexts. Planning, files, summaries and subagents are simply these four actions in practice.

There is also a cost reason. In a basic loop, the whole history is sent to the model again at every step. If each step adds about 2,000 tokens, then step 1 sends 2,000, step 2 sends 4,000, and so on. After 50 steps the total sent is 2,000 multiplied by the sum of 1 to 50, which is about 2.55 million tokens. Keeping the context small therefore saves a great deal of money. **Prompt caching**, where the provider reuses computation for an unchanged beginning of the prompt, also helps, which is one reason to keep the start of the context stable.

## 14. Writing good subagent tasks

A subagent cannot read the main agent's mind. A task such as "look into pricing" is too vague. A good task states the **objective**, the necessary **background**, the **boundaries** of what to include and exclude, the **tools or sources** to prefer and the **format of the answer**. For example: "Find the current pricing model of database A from its official pages. Do not compare it with others. Return the pricing units, the free limits and the source links, and say clearly if something could not be found."

When a subagent is defined in the Deep Agents library, it is typically given a name, a description that tells the main agent when to use it, its own instructions, and optionally its own tools and model. The description is important, because the main agent chooses a subagent by reading it, just as it chooses a tool.

Parallel subagents work best on **reading** tasks, such as research, where their results can simply be combined. They are harder to use for **writing** tasks, such as editing the same code, because each makes assumptions the others cannot see. In that case it is often safer to let one agent do the writing.

## 15. Human approval in a deep agent

You can mark particular tools as needing approval, such as deleting a file, running a shell command or sending an email. When the agent requests such a tool, the run pauses using LangGraph's interrupt mechanism. A person can then approve the action, edit its inputs or reject it, and the run resumes. This needs a checkpointer so that the paused state is saved.

Choose these points carefully. If everything needs approval, people stop reading and simply click yes, which is called **approval fatigue**. Let harmless reading actions run freely, and ask for approval only where a mistake would matter.

## 16. A second example: a coding agent

Suppose the task is to fix a failing test in a large project. The agent first searches the files and reads only the relevant parts, since loading the whole project would be impossible. It writes a short plan. It runs the test in a **sandbox** to see the actual error. It may ask a subagent to explore how a certain function is used across the code. It edits the file, runs the test again and, if it still fails, studies the new message and revises its plan. Finally it runs the other tests to make sure nothing else broke, and reports what it changed.

This example shows why coding is a good fit for agents. The environment gives **clear feedback**: a test passes or fails. Where feedback is weak, as in judging whether an essay is persuasive, agents are much harder to trust. Watch also for a model that makes a test pass the wrong way, for instance by changing the test itself. Permissions and review should prevent this.

## 17. How to debug a deep agent

Begin with the trace and find the **first** step where things went wrong, not the last. Ask whether the agent had the information it needed at that moment. If it did not, the problem is in context management, such as a summary that dropped a detail or a subagent given too little background. If it had the information but chose badly, look at the instructions and tool descriptions, or use a stronger model. Then add the case to your evaluation set so the same failure is noticed if it returns.

## 18. Interview questions with answers

Say your own answer aloud before reading each one.

**What is a deep agent?** An agent designed for long and complex tasks. It uses the usual tool loop, supported by detailed instructions, planning, a file system and subagents.

**How is it different from a simple ReAct agent?** A simple agent keeps everything in one growing context and decides one step at a time. A deep agent plans explicitly, stores information outside the context and delegates subtasks.

**Why does a to-do list help if it does nothing?** It forces the plan to be written down and keeps the goal and progress in front of the model.

**Why use subagents?** To isolate context, specialise and work in parallel. Only the result returns to the main agent.

**Why give an agent a file system?** To keep large information out of the context while still being able to retrieve it later.

**When would you not use a deep agent?** For short, well-defined tasks. The added cost, delay and unpredictability would bring little benefit.

**What are the main risks?** Runaway cost, compounding errors, information lost in summaries, conflicting subagents and prompt injection.

## 19. The whole idea in one paragraph

A simple agent struggles with long tasks because it loses its plan and drowns in its own context. A deep agent keeps the same loop and adds support around it: careful instructions, a to-do list to plan, files to hold information, subagents to take on side tasks with clean contexts, and summarization and memory to manage what is remembered. LangChain's Deep Agents library packages these on top of LangGraph. The approach is powerful for open-ended work, but it needs limits, permissions, verification and evaluation, and it should be chosen only when a simpler design is not enough.
