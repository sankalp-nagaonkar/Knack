# Third-party notices

The MIT license covers original Knack code, not third-party data, libraries or weights. Use data you have permission to use. Dependencies are installed separately and remain under their own licenses. No endorsement is implied.

## Demo data

The sample history adapts [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data) by PolyAI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected three categories, renamed the labels, trimmed whitespace and removed duplicates. See [the provenance](src/knack/samples/source.json) and Casanueva et al. (2020), [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). The separate illustrative inbox is [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

## Dataset metadata

The [offline catalog](src/knack/public_datasets.json) selects and reformats class names, column information and file identities from the following pinned sources. Knack adds scope notes, search terms and aliases. The full datasets are **not** bundled. Review each publisher's terms and attribution requirements before importing, training or sharing results.

- [PolyAI BANKING77](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as above.
- [SNIPS built-in intents, Sonos NLU benchmark](https://huggingface.co/datasets/sonos-nlu-benchmark/snips_built_in_intents/tree/7a3f9329f396a746c867f370c7ab210dff9c789b), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- [Google Research Datasets, Poem Sentiment](https://huggingface.co/datasets/google-research-datasets/poem_sentiment/tree/685b95a2787a869b7bae6c4480810f57fe23b48e), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Optional Parquet support uses [Apache Arrow / PyArrow](https://arrow.apache.org/) (Apache-2.0), installed separately.

## Optional models and skills

The release contains Knack's own loaders, recipes and catalog, **not** pretrained weights, external skills or installed third-party libraries. Check the applicable terms before use or redistribution.

- [Laya](https://github.com/NandhaKishorM/laya) 0.6.0 (Apache-2.0) and [its general decision checkpoint](https://huggingface.co/convaiinnovations/laya/tree/ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5) (Apache-2.0). Supervised Knack training initializes its own encoder; it does not copy the pretrained weights.
- [HuggingFaceTB SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3) (Apache-2.0). The adapter requires a separately supplied base. Optional libraries include [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [huggingface_hub](https://github.com/huggingface/huggingface_hub), [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision) and [Pillow](https://github.com/python-pillow/Pillow); consult their distributions for component licenses and notices.
- [Hugging Face Skills](https://github.com/huggingface/skills/tree/a36995947892afcd42e27f168c9d9962f54ff273) repository license Apache-2.0. [Explicit export](docs/hf-skills.md) retains the original license and individual skill declarations. Consult both, as declarations can differ. The separate [Sentence Transformers experiment](scripts/skill_proof/README.md) adapts the training example for offline CPU use; see its [Apache license](scripts/skill_proof/LICENSE-APACHE). It is not a shipped model runtime.

## TuiML

[The TuiML developers](https://github.com/tuiml/tuiml), release 0.2.0. Optional training dependency. License from the published wheel:

```
BSD 3-Clause License

Copyright (c) 2026, The TuiML developers

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
