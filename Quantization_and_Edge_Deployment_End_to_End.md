# Quantization and Edge Deployment: End to End (in Simple English)

Read this like a story, from top to bottom. Each section starts where the previous one ended. After each section, stop and explain it aloud in your own words.

---

## 1. The problem: models are big

A model is mostly a huge collection of numbers called weights. A model with 1 billion parameters stored in 32-bit form needs about 4 GB just for the weights, and in 16-bit form about 2 GB. A model with 70 billion parameters in 16-bit form needs about 140 GB. Such models are expensive to run, and many devices, such as phones, laptops, cameras or cars, cannot hold them comfortably.

There are several ways to make models cheaper. **Quantization** stores numbers with fewer bits. **Pruning** removes weights that matter little. **Distillation** trains a small model to imitate a big one. We can also design small models from the start, and we can use smarter software to run them. This file is mainly about quantization, and then about running models close to the user.

## 2. How computers store numbers

**FP32** is the 32-bit floating point format. It has a wide range and good precision. **FP16** uses 16 bits, with less precision and a much narrower range, so very large numbers can overflow. **BF16** also uses 16 bits but keeps the wide range of FP32 and gives up some precision, which makes it popular for training.

**INT8** is an 8-bit integer and can hold only 256 different values, from -128 to 127. **4-bit** formats have only 16 possible values. Fewer bits mean less memory and less data to move, but also less ability to represent small differences.

## 3. The core idea of quantization

**Quantization** maps many possible real values onto a small set of integer values. We keep a little extra information so that we can map them back approximately.

The common method uses two numbers. The **scale** is the size of one integer step. The **zero point** is the integer that represents the real value zero.

```
quantize:    q = round(x / scale) + zero_point
dequantize:  x ≈ scale × (q − zero_point)

scale = (max − min) / (number of integer steps)
```

Let us try it. Suppose the real values lie between -1.00 and 1.55, and we use INT8, which has 255 steps. The range is 2.55, so the scale is 0.01. The lowest value, -1.00, should map to -128, which gives a zero point of -28. Now take x equal to 0.503. Dividing by 0.01 gives 50.3, which rounds to 50, and adding the zero point gives 22. To go back, we compute 0.01 × (22 + 28), which is 0.50. The small difference between 0.503 and 0.50 is the **quantization error**. Values outside the chosen range are cut off, which is called **clipping**.

## 4. Choices we must make

In **symmetric** quantization the range is centred on zero and the zero point is simply zero, which makes calculations simpler. In **asymmetric** quantization the range can be lopsided, as in our example, which fits data that is mostly on one side.

We must also decide how much data shares one scale. **Per-tensor** quantization uses one scale for a whole matrix. **Per-channel** quantization uses one for each row or column, and **per-group** quantization uses one for every small group, for example 128 weights. Finer groups are more accurate but need more stored scales.

The reason this matters is **outliers**. If a few values are far larger than the rest, one shared scale must stretch to cover them, and all the ordinary values get squeezed into very few integer steps.

Finally, we choose what to quantize. **Weight-only** quantization compresses the weights but does calculations in higher precision. Quantizing **weights and activations** allows integer arithmetic, but activations are harder because they change with every input.

## 5. When to quantize: PTQ and QAT

**Post-Training Quantization**, or **PTQ**, takes an already trained model and quantizes it. It is quick and needs little or no training data.

PTQ comes in two main styles. In **dynamic quantization**, weights are converted in advance, while the ranges of activations are measured on the fly during inference. In **static quantization**, we first run some sample inputs through the model, a step called **calibration**, record typical activation ranges and fix the scales. Static quantization can be faster at run time, but it depends on the calibration data being similar to real use.

**Quantization-Aware Training**, or **QAT**, imitates quantization during training or fine-tuning, so the model learns to cope with the rounding. Because rounding has no useful gradient, training uses a trick called the **straight-through estimator**, which passes the gradient through as if rounding had not happened. QAT usually gives better accuracy, especially at very low bits, but it costs training time and data.

## 6. INT8 for large models: bitsandbytes

**bitsandbytes** is a popular library for 8-bit and 4-bit models. Its 8-bit method is called **LLM.int8()**. Large language models have a few activation features with unusually large values. LLM.int8() separates these outliers and processes them in 16-bit, while everything else is multiplied in 8-bit. This protects accuracy.

The library also provides 4-bit formats, including **NF4**, which is used in QLoRA. Its main strength is convenience: the model is quantized as it is loaded, with no calibration data. It was built mainly with GPUs in mind. Support for CPUs and other hardware depends on the version, and saving memory does not automatically make generation faster.

## 7. GPTQ: careful 4-bit quantization

Simply rounding every weight to 4 bits damages a model badly. **GPTQ** is a smarter post-training method that quantizes weights while trying to keep each layer's **output** close to the original.

It works through the model one layer or block at a time. It passes a small **calibration dataset** through the model to see what inputs each layer receives. Then it quantizes the weights in a layer column by column. After rounding some weights, it **adjusts the remaining ones** to make up for the error just introduced. To decide how to adjust, it uses approximate **second-order information**, which tells how sensitive the output is to changes in different weights.

Typical settings are 4 bits with a group size of 128. The result depends on the calibration data. GPTQ is a weight-only method, so activations stay in higher precision. **GPTQModel** is a library for creating and running such models. Which hardware and speed-up routines are available depends on its version.

## 8. Other methods worth knowing

**AWQ**, or Activation-aware Weight Quantization, notices that a small fraction of weights matter much more than others, as judged by the activations, and protects them by rescaling. **SmoothQuant** moves some of the difficulty from activations into weights, so that both can be quantized to 8 bits. **FP8** is an 8-bit floating point format supported by newer accelerators. Researchers have also explored extremely low precision, such as ternary weights that take only three values. The **KV cache** can be quantized too, which helps with long contexts.

## 9. GGUF and llama.cpp

**llama.cpp** is a C and C++ engine for running language models efficiently on ordinary hardware, including CPUs and Apple chips, with optional GPU help. **GGUF** is the file format it uses. One file holds the weights together with information such as the tokenizer and model settings.

It is important to be exact here. GGUF is a **file format**, not a quantization method in itself. A GGUF file can store 16-bit weights or one of many quantized types. The usual route is to convert the original model into GGUF and then quantize it with llama.cpp's tool. Taking a model that was already quantized with another method and converting it is generally not the normal path, and quantizing twice adds error.

You will see names such as **Q8_0**, **Q5_K_M** or **Q4_K_M**. The number roughly tells the bits per weight, K refers to a newer family of block-based schemes, and the final letter indicates a size variant, with M meaning medium. llama.cpp can **memory-map** the file, which helps it load quickly, and you can choose the number of threads and how many layers to place on a GPU.

## 10. ONNX and ONNX Runtime

**ONNX**, the Open Neural Network Exchange, is a common format that describes a model as a graph of operations. It lets a model trained in one framework run elsewhere. **ONNX Runtime** is an engine that executes such graphs. **Hugging Face Optimum** helps export Transformer models to ONNX, optimise them and quantize them.

Much of the speed gain comes from **graph optimisation**. **Operator fusion** combines several small operations, such as the parts of attention or layer normalization, into one efficient operation. **Constant folding** calculates fixed values in advance. Unused parts are removed. ONNX Runtime also uses **execution providers**, which are plug-ins for particular hardware such as ordinary CPUs, NVIDIA GPUs or mobile accelerators.

For generation, it is important that the exported model supports the **KV cache**. Without it, generation recomputes past tokens and is very slow. Exporting can also fail on unsupported operations, and you should always check that the exported model produces outputs close to the original.

## 11. Why quantization may or may not make things faster

Generating text has two phases. **Prefill** processes the prompt and does a lot of calculation in parallel. **Decode** produces one token at a time, and for each token the weights must be read from memory. Decode is therefore usually limited by **memory bandwidth**.

This gives a handy estimate. If a model occupies 0.75 GB and memory can deliver 50 GB per second, the model cannot be read more than about 66 times per second, so one stream cannot exceed roughly 66 tokens per second. Making the model smaller raises this ceiling.

But smaller does not always mean faster. The processor and software must have efficient routines, often called **kernels**, for that format. If the runtime has to convert numbers back to higher precision in a slow way, a quantized model can even run slower. CPUs benefit from **SIMD** instructions, which process several numbers at once, such as AVX2, AVX-512 and VNNI on Intel and AMD, or NEON on ARM. The number of threads also matters, and more threads than physical cores often does not help.

## 12. Measuring properly

To compare model versions fairly, start with a clear **baseline** and change one thing at a time. If you compare one format in one engine with another format in a different engine, you cannot tell whether the gain came from the format or from the engine.

Measure **size on disk** and, more importantly, **peak memory** while running. For speed, measure **time to first token**, **tokens per second** and total latency, and report typical and slow cases, such as the 50th and 95th percentile. Use the same hardware, prompts, output length and settings, ignore the first warm-up runs, and repeat several times.

For quality, **perplexity** on a held-out text is a quick signal, but also use task benchmarks and read real outputs. When you say "accuracy retention", define it clearly.

```
accuracy retention = score of quantized model / score of baseline model
```

If the baseline scores 60 percent and the quantized model 57 percent, the retention is 95 percent, even though neither is 95 percent accurate. Always name the dataset and the number of examples.

## 13. A worked memory estimate

Take a model with about 1.2 billion parameters, roughly the size of Llama 3.2 1B. In FP16, each parameter takes 2 bytes, giving about 2.5 GB. In INT8 it takes 1 byte, about 1.2 GB. At 4 bits it takes half a byte, about 0.6 GB, and with scales and some layers kept in higher precision the real figure is somewhat larger.

This is only the weights. Running the model also needs memory for the KV cache, activations and the runtime itself. So the reduction you observe in total memory is usually smaller than the reduction in weight size, and you should say which of the two you are reporting.

## 14. Edge deployment

**Edge deployment** means running the model on or near the device where the data is produced, such as a phone, laptop, camera, car or factory machine, instead of in a distant data centre.

It brings real benefits. There is no network delay, it can work offline, private data can stay on the device, and there is no server cost for each request. It also has limits. Memory, computing power and storage are small. Batteries drain, and a device that gets hot will slow itself down, which is called **thermal throttling**. Devices differ widely from one another, and updating models on many of them is harder than updating one server.

The hardware may include a CPU, a GPU, and often an **NPU** or similar accelerator made for neural networks. The software must match. **LiteRT**, the newer name for TensorFlow Lite, runs models on mobile and embedded devices. Google's **AI Edge** tools and on-device models such as **Gemini Nano** are worth knowing about for a Google interview. Other options include **ExecuTorch** from the PyTorch family, **Core ML** on Apple devices, **TensorRT** on NVIDIA hardware, ONNX Runtime and llama.cpp. Check current documentation, because this area changes quickly.

## 15. How to approach an edge deployment problem

Suppose the interviewer says, "Put a text assistant on a mid-range phone." Begin with questions. What exactly must it do, how fast must it respond, how much memory may it use, must it work offline, which devices must be supported, and what quality is acceptable?

Then choose the smallest model that can do the job, possibly after distillation or fine-tuning. Quantize it and measure quality. Convert it for a suitable runtime and use the available accelerator, with a fallback to the CPU. Keep memory low by limiting context length and managing the KV cache. Test on **real devices**, including long sessions that reveal heat and battery problems. Finally, plan model updates, staged rollout, monitoring that respects privacy, and a **hybrid** design in which easy requests stay on the device and hard ones go to a server, with the user's consent.

## 16. Serving on servers

In data centres, goals shift toward serving many users at once. **Continuous batching** adds and removes requests from a running batch. **Paged attention**, used in vLLM, manages the KV cache in small blocks to reduce wasted memory. **Speculative decoding** lets a small model draft tokens that the large model verifies. **FlashAttention** makes attention more memory efficient. NVIDIA's **TensorRT-LLM** is another common engine. Be aware of the trade-off between **throughput**, the total work done per second, and **latency**, the waiting time for one user.

## 17. Problems you are likely to meet

These difficulties are common in quantization and deployment work.

Library versions may not match, so that a quantization package fails to install or load because of the versions of PyTorch or the GPU drivers. Some features need a GPU and behave differently, or are unavailable, on a CPU. GPTQ calibration may run out of memory or take a long time, and poor calibration data can hurt quality. A quantized model may produce repeated or meaningless text, often because of a wrong chat template, wrong settings or too aggressive quantization. An export to ONNX may fail or create a model without proper KV cache support. Speed measurements may vary a lot between runs because of warm-up, background programs or heat. And memory measured by different tools may disagree, so you must decide what you are measuring.

For each problem, the good habit is the same: reduce it to a small test, compare with the baseline and change one thing at a time.

## 18. Interview questions with answers

Say your own answer aloud before reading each one.

**What is quantization?** Representing weights, and sometimes activations, with fewer bits using a scale and possibly a zero point, to reduce memory and often improve speed, at some cost in precision.

**What is the difference between PTQ and QAT?** PTQ quantizes a trained model with little or no extra training. QAT simulates quantization during training, usually giving better accuracy for more effort.

**Dynamic or static quantization?** Dynamic measures activation ranges during inference. Static fixes them beforehand using calibration data.

**How does GPTQ differ from simple rounding?** It quantizes layer by layer using calibration data and updates the remaining weights to compensate for rounding error, guided by approximate second-order information.

**How does LLM.int8() keep accuracy?** It handles outlier activation features in 16-bit and the rest in 8-bit.

**What is GGUF?** A file format used by llama.cpp that stores weights and model information. The weights inside may use various precision types.

**Why does ONNX Runtime speed up inference?** It optimises the computation graph, for example by fusing operators, and uses efficient routines suited to the hardware.

**Why might a quantized model be slower?** The hardware or runtime may lack efficient routines for that format, so extra conversion work outweighs the saved memory traffic.

**How would you choose a precision?** I set limits for memory, speed and quality, benchmark several options on the target hardware, and choose the one that meets all limits with the best quality.

**4-bit lost too much quality. What can you do?** Try better calibration data or a smaller group size, keep sensitive layers in higher precision, use 5 or 8 bits, try another method, or use QAT.

**What limits token generation speed?** Usually memory bandwidth during decoding, and compute during prefill.

## 19. The whole idea in one paragraph

Large models are expensive because they hold billions of numbers. Quantization stores those numbers with fewer bits, using scales to convert back approximately. PTQ does this after training, while QAT prepares the model during training. Methods such as LLM.int8(), GPTQ and AWQ protect accuracy in different ways. Tools such as llama.cpp with GGUF files and ONNX Runtime make models run efficiently on available hardware. Edge deployment brings the model to the device, giving privacy and low delay under tight limits. In all of this, the deciding skill is careful measurement of memory, speed and quality against a fair baseline.
