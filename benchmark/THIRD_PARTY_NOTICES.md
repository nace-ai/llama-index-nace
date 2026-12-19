# Third-party notices

## BEIR (SciFact, FiQA-2018, NFCorpus)

The reranking benchmark uses the BEIR versions of [SciFact](https://huggingface.co/datasets/BeIR/scifact),
[FiQA-2018](https://huggingface.co/datasets/BeIR/fiqa) and
[NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus) from HuggingFace, whose dataset cards
list CC BY-SA 4.0 (Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of
Information Retrieval Models*, NeurIPS 2021 Datasets and Benchmarks). `results/rerank-*.jsonl` hold
only query and document ids and relevance grades, no text. The raw datasets are downloaded
separately and are not committed to this repository.

## HaluEval

The faithfulness benchmark uses the [HaluEval QA dataset](https://github.com/RUCAIBox/HaluEval).
Some feedback snippets in `results/faithfulness-*.jsonl` quote or paraphrase its passages.
The raw dataset is downloaded separately and is not committed to this repository.

The following notice is reproduced from
[HaluEval's license](https://github.com/RUCAIBox/HaluEval/blob/main/LICENSE):

```text
MIT License

Copyright (c) 2020 RUCAIBox

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
