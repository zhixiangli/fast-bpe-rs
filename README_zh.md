# fast-bpe-rs

[![CI](https://github.com/zhixiangli/fast-bpe-rs/workflows/CI/badge.svg)](https://github.com/zhixiangli/fast-bpe-rs/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fast-bpe-rs)](https://pypi.org/project/fast-bpe-rs/)
[![crates.io](https://img.shields.io/crates/v/fast-bpe-rs)](https://crates.io/crates/fast-bpe-rs)
[![docs.rs](https://img.shields.io/docsrs/fast-bpe-rs)](https://docs.rs/fast-bpe-rs)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/fast-bpe-rs/)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-orange)](https://crates.io/crates/fast-bpe-rs)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[English](README.md) | 中文

`fast-bpe-rs` 是一个采用 Apache-2.0 协议的 Rust 与 Python 字节级 BPE（Byte Pair Encoding）分词器训练与推理库，支持零拷贝 PyArrow 输入、`tiktoken` 兼容导出以及自定义特殊 token。

在公开 GitHub Actions 对比基准（`wikitext-103-raw-v1`，词表 `32768`，[run `51873401053`](https://github.com/zhixiangli/fast-bpe-rs/actions/runs/51873401053)）中，`fast-bpe-rs` 在 BPE 训练、全部 4 项 Python 推理测试（含最低峰值 RSS）以及全部 3 项 GPT 切分纯 Rust 推理测试中均位列 **#1**，对比对象涵盖 [openai/tiktoken](https://github.com/openai/tiktoken)、[huggingface/tokenizers](https://github.com/huggingface/tokenizers)、[karpathy/rustbpe](https://github.com/karpathy/rustbpe)、[karpathy/minbpe](https://github.com/karpathy/minbpe) 与 [github/rust-gems](https://github.com/github/rust-gems)（`bpe`）。

## 基准测试

以下数据均在公开 GitHub Actions `ubuntu-latest`（4 CPU、15.6 GiB RAM）通过 [`.github/workflows/benchmark.yml`](.github/workflows/benchmark.yml) 测得（[run `51873401053`](https://github.com/zhixiangli/fast-bpe-rs/actions/runs/51873401053)，commit `687bd74`，Rust/Python 源码与 `v0.7.2` 完全一致；1 轮预热 + 3 轮交错计时；共享词表推理均已验证逐 token ID 严格一致）。完整脚本与公平性说明见 [`benchmarks/README.md`](benchmarks/README.md)。

### 训练

语料：`wikitext-103-raw-v1`（1,165,029 条文档，539.30 MB UTF-8，词表 `32768`）。运行器：`AMD EPYC 9V45`（4 CPU），Python `3.12.16`。

| 排名 | 库 | 版本 | 输入 | 中位数耗时 (s) | 吞吐量 (MB/s) | 峰值 RSS (MiB) | 相对耗时 |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| **1** | **`fast-bpe-rs`**（`train_arrow`） | `0.7.2`\* | arrow-ipc（`Utf8`） | **10.85** | **49.72** | **1183.2** | **1.00×** |
| **1** | **`fast-bpe-rs`**（`train`） | `0.7.2`\* | Python `list[str]` | **11.29** | **47.75** | 1523.9 | 1.04× |
| 2 | [karpathy/rustbpe](https://github.com/karpathy/rustbpe) | `0.1.0` | Python `list[str]` | 17.16 | 31.42 | 1269.5 | 1.58× |
| 3 | [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | `0.23.3` | Python `list[str]` | 33.23 | 16.23 | 1531.8 | 3.06× |

在小规模训练切片（`wikitext-2-raw-v1`，200 条文档，词表 `1024`，`AMD EPYC 9V74`）上，`fast-bpe-rs` 同样位列 **#1**（**`0.0115 s`**，对比 `rustbpe` `0.0136 s` [`1.18×`]、`tokenizers` `0.0311 s` [`2.70×`] 与 [karpathy/minbpe](https://github.com/karpathy/minbpe) `9.3644 s` [`814×`]）。

### Python 推理

语料：`wikitext-103-raw-v1` 测试集（2,891 条文档，1.29 MB UTF-8，词表 `32768`）。运行器：`AMD EPYC 9V45`（4 CPU），Python `3.12.16`。

| 操作 | **`fast-bpe-rs` `0.7.2`\*** | `tiktoken` `0.14.0` | `rustbpe` `0.1.0` | `tokenizers` `0.23.3` | 相对第 2 名加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `encode`（2,891 条文档） | **0.0516 s**（`24.93 MB/s`） | 0.0570 s | 0.1044 s | 0.2415 s | **1.10×**（`tiktoken`） |
| `encode_long`（单条 1.29 MB） | **0.0425 s**（`30.37 MB/s`） | 0.0540 s | 0.0955 s | 0.4454 s | **1.27×**（`tiktoken`） |
| `encode_batch`（2,891 条，并行） | **0.0236 s**（`54.49 MB/s`） | 0.0645 s | 0.0475 s | 0.1233 s | **2.01×**（`rustbpe`）/ **2.73×**（`tiktoken`） |
| `decode`（2,891 条 → `str`） | **0.0054 s**（`237.91 MB/s`） | 0.0095 s | 7.3939 s | 0.0288 s | **1.76×**（`tiktoken`） |
| 峰值 RSS (MiB) | **66.4** | 68.4 | 1273.0† | 262.4 | - |

在 200 条文档 `minbpe` 切片（`0.10 MB`）上，`fast-bpe-rs` 在 `encode`（`0.0039 s` vs. `tiktoken` `0.0042 s`、`minbpe` `0.1406 s`）、`encode_batch`（`0.0017 s` vs. `tiktoken` `0.0043 s`、`minbpe` `0.1424 s`）和 `decode`（`0.0005 s` vs. `tiktoken` `0.0007 s`、`minbpe` `0.0013 s`）中均排名 **#1**。

### 纯 Rust 推理

语料：`wikitext-103-raw-v1` 测试集（2,891 条文档，1.29 MB UTF-8，词表 `32768`）。运行器：`Intel Xeon Platinum 8573C`（4 CPU），`rustc 1.101.0`，两个 crate 均使用 **Rust 默认系统分配器**（未启用 `mimalloc`）。

| 操作 | **`fast-bpe-rs` `0.7.2`\*** | `rust-gems-bpe` `0.2.4` | 加速比 |
| --- | ---: | ---: | ---: |
| `encode_split`（GPT 正则 + 编码） | **0.0439 s**（`29.31 MB/s`） | 0.0513 s（`25.09 MB/s`） | **1.17× (#1)** |
| `encode_split_batch`（Rayon 并行） | **0.0232 s**（`55.54 MB/s`） | 0.0266 s（`48.34 MB/s`） | **1.15× (#1)** |
| `decode_split`（`&[u32] -> Vec<u8>`） | **0.0029 s**（`447.03 MB/s`） | 0.0036 s（`362.52 MB/s`） | **1.23× (#1)** |

*公平性说明：\*Run `51873401053` 运行于 commit `687bd74`（release-please 升版前记录为 `0.7.0`，其与 `v0.7.2` 的 Rust/Python 源码无任何改动）。†`rustbpe` 不支持加载外部词表，因此在未计时准备阶段于同一训练集上自行训练（峰值 RSS 包含该过程），且已验证 token ID 完全一致。`fast-bpe-rs` 的 Python wheel 默认启用 `mimalloc` v3（与 PyPI 一致），纯 Rust `rust-compare` 双方均使用默认分配器。在未切分的原始文本测试（`encode_raw`）中，`fast-bpe-rs` 统一经由 `fancy-regex` 执行 `(?s).+`（不做特定正则捷径），耗时 `0.0264 s`，对比无正则的 `rust-gems-bpe` `encode_via_backtracking(&[u8])`（`0.0241 s`，`1.10×`）。*

## 功能对比

| 库 | 协议 | 语言 | BPE 训练 | 零拷贝 PyArrow | 持久化 / 导出 | 适用场景 |
| --- | --- | --- | --- | --- | --- | --- |
| **`fast-bpe-rs`**（`v0.7.2`） | Apache-2.0 | Rust + Python（PyO3） | 支持（字节级，Rayon 并行） | 支持（`train_arrow`） | JSON `save`/`load`、`.tiktoken` base64、`get_mergeable_ranks` | Rust / Python 高速字节级 BPE 训练与推理，支持 PyArrow 与 `tiktoken` 导出 |
| [openai/tiktoken](https://github.com/openai/tiktoken) | MIT | Rust + Python | 不支持（公开 API 仅推理） | 不支持 | 加载 `.tiktoken` / `mergeable_ranks` | 使用 OpenAI 或已导出 `mergeable_ranks` 词表的高速推理 |
| [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 | Rust（Python、Node.js、WASM） | `0.23`：支持（BPE、WordPiece、Unigram、WordLevel）；`v1.0.x`：暂未提供 Python 训练（需锁定 `0.23` 训练再在 `v1` 加载；Rust 使用不稳定 `tk-train`） | 不支持（`0.23` 接受文件或 Python 迭代器） | `tokenizer.json`（`0.23` 支持 `from_file` 加载 `vocab.json`/`merges.txt`） | 完整分词流水线与 Hugging Face 生态 |
| [karpathy/rustbpe](https://github.com/karpathy/rustbpe) | MIT | Rust + Python（PyO3） | 支持（字节级，Rayon 并行） | 不支持 | `get_mergeable_ranks` / `get_pattern` | 精简 GPT 风格 BPE 训练并导出至 `tiktoken` |
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | MIT | Python | 支持（字节级，单线程） | 不支持 | `.model` / `.vocab` 文件 | 纯 Python 学习与实验 BPE |
| [github/rust-gems](https://github.com/github/rust-gems)（`bpe`） | MIT | Rust | 不支持（推理 / 分块） | 不支持 | `serde` 序列化/反序列化 | 纯 Rust BPE 编码、计数与文档分块 |

## 安装

环境要求：Python `>= 3.10` 或 Rust `>= 1.85`。

```bash
pip install fast-bpe-rs              # Python（导入名为 fast_bpe_rs）
pip install "fast-bpe-rs[arrow]"     # 附带 pyarrow，启用 train_arrow(...)
cargo add fast-bpe-rs                # 纯 Rust crate（默认不依赖 Python，不注册全局分配器）
```

## 快速开始

### Python

`split_pattern` 可省略，默认使用 `BPE.DEFAULT_SPLIT_PATTERN`（GPT 风格正则，同时导出为 `fast_bpe_rs.DEFAULT_SPLIT_PATTERN`）。每个正则匹配结果为独立分块，BPE 合并不会跨越分块边界。

```python
from fast_bpe_rs import BPE

bpe = BPE(r"(?s).+", special_tokens={"<|eos|>": 500})
bpe.train(258, ["banana banana"])

ids = bpe.encode("banana banana<|eos|>")   # [257, 256, 97, 32, 257, 256, 97, 500]
raw = bpe.decode(ids)                      # b'banana banana<|eos|>'
text = bpe.decode_to_string(ids)           # 'banana banana<|eos|>'
```

其中 token `256` 为 `b'an'`（频次相同时按字典序最小的 `(left_id, right_id)` 打破平局），`257` 为 `b'ban'`。

> **警告：** `fast-bpe-rs` 仅编码 `split_pattern` 匹配到的子串。使用 `r"\S+"` 时，未匹配的空白字符会被静默丢弃（例如 `"go stop go"` 解码为 `b'gostopgo'`）。如需无损往返，请使用默认 `BPE()`（GPT 风格正则）或 `r"(?s).+"`。

### 零拷贝 PyArrow 训练

`train_arrow(...)` 直接读取 `string`（`Utf8`）、`large_string`（`LargeUtf8`）和 `string_view`（`Utf8View`）类型的 Arrow `Array` 与 `ChunkedArray` 缓冲区，无需拷贝为 Python `str`，训练期间释放 GIL，并跳过空值与纯空白字符串。

```python
import pyarrow as pa
from fast_bpe_rs import BPE

bpe = BPE(r"(?s).+")
bpe.train_arrow(257, pa.array(["hello world", "hello there", "hello again"]))
# Parquet 文本列：pyarrow.parquet.read_table(path, columns=["text"])["text"]
```

### 持久化与 `tiktoken` 导出

```python
import tiktoken
from fast_bpe_rs import BPE

bpe = BPE(special_tokens={"<|eos|>": 500})
bpe.train(300, ["hello world " * 10])

# 保存/加载完整分词器状态（正则、特殊 token、合并规则）为带版本号的 JSON：
bpe.save("tokenizer.json")
reloaded = BPE.load("tokenizer.json")

# 标准 base64 .tiktoken 格式或直接传入 tiktoken.Encoding：
bpe.save_tiktoken("tokenizer.tiktoken")
from_tiktoken = BPE.load_tiktoken("tokenizer.tiktoken", special_tokens={"<|eos|>": 500})
enc = tiktoken.Encoding(
    name="custom",
    pat_str=bpe.pattern(),
    mergeable_ranks=bpe.get_mergeable_ranks(),
    special_tokens=bpe.special_tokens(),
)
```

### Rust

默认 Cargo 特性为纯 Rust，无 Python 依赖且不注册 `#[global_allocator]`。可选特性：`python`（PyO3 绑定 + `pyo3-log`）、`mimalloc`（`mimalloc` v3 全局分配器，Python wheel 默认启用）和 `arrow`（`train_arrow`，自动启用 `python`）。

```rust
use fast_bpe_rs::BPE;

let mut bpe = BPE::default();
bpe.train(257, ["banana banana"]);

let ids = bpe.encode("banana banana");
assert_eq!(bpe.decode(ids), b"banana banana");
```

如需自定义分割正则或特殊 token，可使用 `BPE::new(Some(pattern), Some([("<pad>", 900_u32)]))`。

## 为什么更快

| 阶段 | 朴素实现 | `fast-bpe-rs` |
| --- | --- | --- |
| 查找最优相邻对（训练） | 每轮重新统计全语料 | 使用频率桶维护当前最高频对 |
| 应用合并（训练） | 重写整个 token 数组 | 在稀疏链表中原地拼接 |
| 更新相邻对频次（训练） | 从头重建计数 | 仅更新受本次合并影响的相邻对 |
| 重复分块（训练） | 逐份独立处理 | 分块去重并按 `u64` 频次加权 |
| 初始统计（训练） | 单线程 | Rayon 并行统计 |
| 编码（推理） | 每次匹配堆分配 + `O(L²)` 重扫 | 流式正则切分 + 惰性整块查表、双字节对查表、栈合并循环与前缀 DAT `O(L)` 回溯（非规范/稀疏词表回退至 `O(L log L)` 堆合并） |
| 解码（推理） | 逐 token 哈希查表 + 未预分配收集 | 惰性连续字节 arena + 稠密 span 表（超大稀疏特殊 token ID 自动走稀疏回退） |

训练复杂度为 `O(N)` 初始化加每次合并的局部 `O(k)` 更新；推理索引通过 `OnceLock` 惰性构建，`train()` 与 `train_arrow()` 零额外开销。

## API 与行为说明

| 接口 | 方法 |
| --- | --- |
| Python（`fast_bpe_rs`，含 `.pyi` 与 `py.typed`） | `BPE(split_pattern=None, special_tokens=None)`、`train(vocab_size, docs)`、`train_arrow(vocab_size, arrow_data)`、`encode(doc, allowed_special="all")`、`encode_ordinary(doc)`、`encode_batch(docs, allowed_special="all")`（Rayon 并行且释放 GIL）、`encode_ordinary_batch(docs)`、`decode(ids) -> bytes`、`decode_to_string(ids) -> str`、`pattern()`、`vocab_size()`、`special_tokens()`、`merges()`、`get_mergeable_ranks()`、`save(path)`、`BPE.load(path)`、`save_tiktoken(path)`、`BPE.load_tiktoken(path, split_pattern=None, special_tokens=None)` |
| Rust（`fast_bpe_rs::BPE`） | `default()`、`new(split_pattern, special_tokens)`、`train(vocab_size, docs)`、`encode(doc)`、`encode_ordinary(doc)`、`encode_with_special(doc, &AllowedSpecial)`、`encode_batch(docs)`、`encode_ordinary_batch(docs)`、`encode_batch_with_special(docs, &AllowedSpecial)`、`decode(ids) -> Vec<u8>`、`pattern()`、`vocab_size()`、`special_tokens()`、`merges()`、`get_mergeable_ranks()`、`save(path)`、`load(path)`、`save_tiktoken(path)`、`load_tiktoken(path, split_pattern, special_tokens)` |

行为约定：

- 基础词表为原始字节 `0..=255`。特殊 token ID 必须唯一且 `>= 256`，按字面量最长匹配优先，不与相邻文本或彼此合并；新学合并 ID 自动跳过已预留的特殊 token ID。
- `decode(...)` 静默跳过未知 token ID；`decode_to_string(...)` 在无效 UTF-8 时抛出 `UnicodeDecodeError`。
- 再次训练会替换已学合并规则，同时保留基础字节词表和特殊 token。训练结束后自动释放临时缓冲区，重叠对（如 `"aaa"`、`"aaaaa"`）按确定性的从左到右顺序合并，计数全部使用 `u64`。

## 局限

- **`load_tiktoken` 要求基础字节使用恒等 rank `0..=255`：** 对单字节重排的词表（如 `cl100k_base`）会以格式错误拒绝。
- **暂不支持流式 Arrow 输入：** `train_arrow(...)` 要求传入的 `Array` / `ChunkedArray` 能放入内存，暂不支持 `RecordBatchReader` 流式训练。
- **仅支持字节级 BPE：** 不包含 WordPiece、Unigram 或 SentencePiece。

## 相关链接与许可协议

- [PyPI](https://pypi.org/project/fast-bpe-rs/) · [crates.io](https://crates.io/crates/fast-bpe-rs) · [docs.rs](https://docs.rs/fast-bpe-rs)
- [基准测试说明（`benchmarks/README.md`）](benchmarks/README.md) · [Criterion 微基准（`benches/bpe_bench.rs`）](benches/bpe_bench.rs) · [HF 数据集训练脚本（`python/train_hf_dataset.py`）](python/train_hf_dataset.py)
- [更新日志](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md) · [Apache-2.0 协议](LICENSE) · [作者更多项目 @zhixiangli](https://github.com/zhixiangli)
