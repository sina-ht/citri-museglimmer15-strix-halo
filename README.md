# Citri for Muse Glimmer 1.5 on Strix Halo

Citri runs Meta's Muse Glimmer 1.5 30B on Strix Halo's integrated RDNA 3.5 GPU (AMD Radeon 8060S/8050S/8040S/890M), with Meta's DFlash2 drafter and the model's vision projector. The engine supports Q8_0 target models and Q8_0 or BF16 DFlash2 drafters.

The table below shows greedy throughput in tokens/s on an AMD Radeon 8060S Graphics (RADV STRIX_HALO), Mesa 26.2.4, with the local Q8_0 target `Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf` (28 GB) and Q8_0 DFlash2 drafter `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2.8 GB), in the default 262,144-token window. Prefill is prompt evaluation; decode is greedy (temperature 0, top-k 1).

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English frozen (59,253 tokens) | 469.3 | 7.31 | 449.9 | 46.72 |
| Python frozen (59,256 tokens) | 470.8 | 7.35 | 450.1 | 41.16 |
| Summary prompt (260 tokens) | 288.9 | 7.63 | 277.8 | 76.38 |

[Strix Halo measurements](benchmark-muse-glimmer.md#strix-halo-measurements) · [Build and use](benchmark-muse-glimmer.md#build-and-use) · [RX 7900 XTX reference](benchmark-muse-glimmer.md#stratas-frozen-prompts)

The model supports contexts up to 1,048,576 tokens. The engine defaults to 262,144 tokens, and an explicit `--context-size` must fit in GPU memory.

This repository is the `MuseGlimmer15/StrixHalo` engine of Citri. The `citri` command, its OpenAI-compatible server and the chat UI come from the [citri core repository](https://github.com/kazuho/citri).

## Install Using Gem

Installing the gem builds the engine. It needs Ruby 3.2 or later with its development headers, Git, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, and `glslc` from shaderc 2025.2 or later.

```sh
gem install citri-museglimmer15-strix-halo
citri --engine MuseGlimmer15/StrixHalo --listen
```

The gem brings in the `citri` gem and fetches the llama.cpp commit it pins. `citri` then serves the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1` and the chat UI at `http://127.0.0.1:8080/`.

The first start downloads Meta's [Muse Glimmer 1.5 30B GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) into the Hugging Face cache: the INT4 model (15.7 GB), its DFlash2 drafter (1.9 GB) and its vision projector (1.7 GB). Later starts reuse them, also offline. A local Q8_0 checkpoint and Q8_0 drafter can be used with `-m` and `--draft`.

On Strix Halo, the server keeps as many sessions of up to 262,144 tokens in GPU memory as fit beside the image encoder (about 33 with the Q8_0 drafter and 37 without it). With the Q8_0 files this uses about 63 GiB with the drafter and about 74 GiB without it, against the ~74 GiB device-local heap; other sessions move to main memory. With the image encoder, fewer sessions fit.

The main options are:

- `-m MODEL`: the model to run. `meta:int4` is the default. The smaller quantizations [provided by unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (`-m unsloth:UD-IQ2_XXS`, for example) are downloaded too, but could be slower. A path runs a local GGUF, including a Q8_0 file.
- `--disable-recode`: run a main model whose Q4_K matrices cannot be recoded for the faster kernels.
- `--listen [HOST:]PORT`: listen on another address. Without `--listen`, `citri` answers one prompt from stdin; the answer goes to stdout and the reasoning to stderr.
- `--context-size N`: the longest session, in tokens (default 262,144, or less to fit in GPU memory).
- `--gpu INDEX`: select a Vulkan GPU; the default prefers Strix Halo RDNA 3.5 integrated GPUs, then an RX 7900 XTX, then other RDNA3 Radeons.
- `--parallel N`: answer up to N requests at a time, in turns of about a second (default 1).
- `--gpu-sessions N`: keep N sessions in GPU memory (default: as many as fit beside the image encoder).
- `--cache-size MIB`: main memory for the other sessions (default 4,096).
- `--draft FILE`, `--mmproj FILE`: use a local drafter or vision projector.
- `--disable-draft`, `--disable-vision`: run without speculative decoding or image input.
- `--chat-template-kwargs JSON`: set variables of the model's chat template; a request's `chat_template_kwargs` override them. For example, the system message starts with today's date, so a conversation is read again from its beginning after midnight; `'{"current_date":""}'` leaves the date out.
- `--enable-tolerant-tool-calls`: rescue broken function calls where possible, if they sometimes come back as text.
- `--enable-progress-report`: emit llama-server-style prompt-processing and decoding progress lines to stderr (`prompt processing, n_tokens = ...` and `n_gen = ..., tg = ..., tg_3s = ...`). SSE `return_progress` remains independent.

`citri --engine MuseGlimmer15/StrixHalo --help` lists all options.

## Building Manually

Build from a checkout with the tools above and Rake, using the `citri` gem for the command and the chat UI:

```sh
gem install citri
git clone https://github.com/sina-ht/citri-museglimmer15-strix-halo.git
cd citri-museglimmer15-strix-halo
git submodule update --init
rake
citri -I lib --engine MuseGlimmer15/StrixHalo --listen
```

`-I lib` adds this checkout to the launcher's load path. `rake test` runs the tests. `bin/citri-bench` measures the engine on the prompts in `benchmarks/` ([how to build and run them](benchmark-muse-glimmer.md#build-and-use)). `rake gem` builds the gem from the checkout.
