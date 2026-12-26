# fast-bpe-rs

[![CI](https://github.com/zhixiangli/fast-bpe-rs/workflows/CI/badge.svg)](https://github.com/zhixiangli/fast-bpe-rs/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fast-bpe-rs)](https://pypi.org/project/fast-bpe-rs/)
[![crates.io](https://img.shields.io/crates/v/fast-bpe-rs)](https://crates.io/crates/fast-bpe-rs)
[![docs.rs](https://img.shields.io/docsrs/fast-bpe-rs)](https://docs.rs/fast-bpe-rs)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/fast-bpe-rs/)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-orange)](https://crates.io/crates/fast-bpe-rs)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[English](README.md) | 中文

`fast-bpe-rs` 是一个基于 Apache-2.0 协议的 Rust 和 Python 库，用于字节级 Byte Pair Encoding（BPE）分词器训练与分词，支持零拷贝 PyArrow 字符串输入、`tiktoken` 兼容的合并规则导出以及调用方自定义的特殊 token。

当前仓库提供以下接口：

- 纯 Rust `BPE` 类型：`fast_bpe_rs::BPE`（默认不依赖 Python，也不注册全局分配器）
- 带类型存根的 Python `BPE` 类：`from fast_bpe_rs import BPE`（包含 `fast_bpe_rs.pyi` 和 `py.typed`）
- 通过 `train(...)` 从 Python 字符串训练，或通过 `train_arrow(...)` 从 PyArrow 字符串数组训练
- `encode(...)`（支持 `allowed_special`）、`encode_ordinary(...)`、并行 `encode_batch(...)` / `encode_ordinary_batch(...)`、`decode(...)` 和 `decode_to_string(...)`
- 具有固定 token ID 的自定义特殊 token
- 词表检查、带版本号的 JSON `save(...)` / `load(...)`，以及 `tiktoken` 兼容的 `get_mergeable_ranks()`、`save_tiktoken(...)` 和 `load_tiktoken(...)`

## 环境要求

- Python `>= 3.10`
- Rust `>= 1.85`

## 安装

安装 Python 包：

```bash
pip install fast-bpe-rs
```

如需使用 `train_arrow(...)`，请安装包含 `pyarrow` 的 `arrow` 可选依赖：

```bash
pip install "fast-bpe-rs[arrow]"
```

如需直接使用 Rust crate：

```bash
cargo add fast-bpe-rs
```

## Python 快速开始

在 PyPI 上的包名为 `fast-bpe-rs`，Python 导入名为 `fast_bpe_rs`。

```python
from fast_bpe_rs import BPE

bpe = BPE(r"(?s).+")
bpe.train(258, ["banana banana"])

ids = bpe.encode("banana banana")
raw = bpe.decode(ids)
text = bpe.decode_to_string(ids)

print(ids)   # [257, 256, 97, 32, 257, 256, 97]
print(raw)   # b'banana banana'
print(text)  # banana banana
```

其中 token `256` 是学到的合并 `b'an'`（频次相同时按字典序最小的 `(left_id, right_id)` 打破平局），`257` 是 `b'ban'`。

## 分割正则（Split Patterns）

在 Python 中，`split_pattern` 为可选参数；省略或传入 `None` 时默认使用 `BPE.DEFAULT_SPLIT_PATTERN`（同时导出为 `fast_bpe_rs.DEFAULT_SPLIT_PATTERN`）。每个正则匹配结果会成为一个独立分块（chunk），BPE 合并不会跨越分块边界。

常见选择：

- `r"(?s).+"`：将整条输入字符串视为单个可合并分块
- `r"\S+"`：仅在非空白连续片段内合并（会丢弃未匹配的空白字符，见下方警告）
- GPT 风格正则：更贴近常见的自然语言分词行为，同时保留空白字符

> **警告：** `fast-bpe-rs` 只会编码 `split_pattern` 匹配到的子串。使用 `r"\S+"` 时，未被匹配的空白字符（空格、制表符和换行符）会在编码阶段被静默丢弃。例如，用 `BPE(r"\S+")` 编码 `"go stop go"` 后再解码会得到 `b'gostopgo'`。如需无损往返编码，请使用同时匹配空白字符的正则（例如 `r"(?s).+"` 或下方的 GPT 风格正则）。

GPT 风格正则示例：

```python
GPT_SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
)

bpe = BPE(GPT_SPLIT_PATTERN)
```

Rust API 通过 `BPE::DEFAULT_SPLIT_PATTERN` 暴露相同的默认正则，并在 `BPE::default()` 与 `BPE::new(None, ...)` 中默认使用它。

## 持久化与 `tiktoken` 导出

使用带版本号的 JSON 保存和加载完整分词器（包含分割正则、特殊 token 和学到的合并规则）：

```python
from fast_bpe_rs import BPE

bpe = BPE(special_tokens={"<|eos|>": 500})
bpe.train(300, ["hello world " * 10])
bpe.save("tokenizer.json")
reloaded = BPE.load("tokenizer.json")
```

直接导出可合并 rank 给 `tiktoken`（特殊 token 单独保存）：

```python
import tiktoken

enc = tiktoken.Encoding(
    name="custom",
    pat_str=bpe.pattern(),
    mergeable_ranks=bpe.get_mergeable_ranks(),
    special_tokens=bpe.special_tokens(),
)

# 或读写标准 base64 `.tiktoken` 行格式：
bpe.save_tiktoken("tokenizer.tiktoken")
from_tiktoken = BPE.load_tiktoken("tokenizer.tiktoken", special_tokens={"<|eos|>": 500})
```

## 特殊 Token

特殊 token 按字面量匹配（最长匹配优先），并始终保留你指定的固定 ID。

```python
from fast_bpe_rs import BPE

bpe = BPE(
    r"(?s).+",
    {
        "<pad>": 900,
        "<eos>": 901,
    },
)

bpe.train(905, ["a<pad>a", "<pad><eos><pad>"])
ids = bpe.encode("a<pad><eos>a")

print(ids)                     # [97, 900, 901, 97]
print(bpe.decode([900, 901]))  # b'<pad><eos>'
```

代码强制执行以下规则：

- 特殊 token ID 必须唯一
- 特殊 token ID 必须 `>= 256`
- 训练期间 `256..vocab_size` 范围内分配的新合并 ID 会跳过已预留的特殊 token ID
- 特殊 token 不会与相邻文本合并
- 特殊 token 之间不会互相合并

## 从 PyArrow 训练

Python 绑定支持直接从 PyArrow 字符串 `Array` 或 `ChunkedArray` 训练。

```python
import pyarrow as pa
from fast_bpe_rs import BPE

bpe = BPE(r"(?s).+")
docs = pa.array(["hello world", "hello there", "hello again"])

bpe.train_arrow(257, docs)
print(bpe.encode("hello world"))  # [256, 108, 108, 111, 32, 119, 111, 114, 108, 100]
```

使用说明：

- `train_arrow(...)` 支持 `string`（`Utf8`）、`large_string`（`LargeUtf8`）和 `string_view`（`Utf8View`）类型的 Arrow `Array` 与 `ChunkedArray`
- 空值（null）会被跳过
- 仅包含空白字符的字符串会被跳过
- 直接读取 Arrow 缓冲区，无需先将文本拷贝为 Python `str` 对象，且 Rust 训练期间会释放 Python GIL
- 对于 Parquet 文件，可先将文本列读入内存后传入（例如 `pyarrow.parquet.read_table(path, columns=["text"])["text"]`）

## Rust 快速开始

默认情况下 Rust crate 不启用任何可选特性（纯 Rust、无 Python 依赖、不注册 `#[global_allocator]`）。可选 Cargo 特性：

- `python`：启用 PyO3 绑定（`PyBPE` 与 `fast_bpe_rs` 扩展模块）和 `pyo3-log`
- `mimalloc`：将 `mimalloc` v3 注册为 `#[global_allocator]`（Python wheel 通过 `pyproject.toml` 启用）
- `arrow`：启用 `train_arrow(...)` 零拷贝 PyArrow 输入（自动启用 `python`）

```rust
use fast_bpe_rs::BPE;

let mut bpe = BPE::default();
bpe.train(257, ["banana banana"]);

let ids = bpe.encode("banana banana");
let bytes = bpe.decode(ids);

assert_eq!(bytes, b"banana banana");
```

如需在 Rust 中自定义分割正则或特殊 token：

```rust
use fast_bpe_rs::BPE;

let mut bpe = BPE::new(
    Some(r"\S+"),
    Some([("<pad>", 900_u32), ("<eos>", 901_u32)]),
)
.expect("valid config");
```

## 公开 API

Python（随包提供 `fast_bpe_rs.pyi` 与 `py.typed` 类型标记）：

- `BPE(split_pattern=None, special_tokens=None)`（`BPE.DEFAULT_SPLIT_PATTERN` / `DEFAULT_SPLIT_PATTERN`）
- `train(vocab_size, docs)`
- `train_arrow(vocab_size, arrow_data)`
- `encode(doc, allowed_special="all") -> list[int]`（支持 `"all"`、`"none"` 或特殊 token 字符串集合；释放 GIL）
- `encode_ordinary(doc) -> list[int]`
- `encode_batch(docs, allowed_special="all") -> list[list[int]]`（Rayon 并行；释放 GIL）
- `encode_ordinary_batch(docs) -> list[list[int]]`
- `decode(token_ids) -> bytes`
- `decode_to_string(token_ids) -> str`
- `pattern() -> str`、`vocab_size() -> int`、`special_tokens() -> dict[str, int]`、`merges() -> list[tuple[tuple[int, int], int]]`、`get_mergeable_ranks() -> dict[bytes, int]`
- `save(path)`、`BPE.load(path)`（JSON）
- `save_tiktoken(path)`、`BPE.load_tiktoken(path, split_pattern=None, special_tokens=None)`（`.tiktoken` base64）

Rust：

- `BPE::default()`、`BPE::new(split_pattern, special_tokens) -> Result<BPE, BPEError>`
- `BPE::train(vocab_size, docs)`
- `BPE::encode(doc) -> Vec<u32>`、`BPE::encode_ordinary(doc) -> Vec<u32>`、`BPE::encode_with_special(doc, &AllowedSpecial) -> Vec<u32>`
- `BPE::encode_batch(docs)`、`BPE::encode_ordinary_batch(docs)`、`BPE::encode_batch_with_special(docs, &AllowedSpecial)`
- `BPE::decode(token_ids) -> Vec<u8>`
- `BPE::pattern()`、`BPE::vocab_size()`、`BPE::special_tokens()`、`BPE::merges()`、`BPE::get_mergeable_ranks()`
- `BPE::save(path)`、`BPE::load(path)`、`BPE::save_tiktoken(path)`、`BPE::load_tiktoken(path, split_pattern, special_tokens)`

## 行为说明

- 基础词表为原始字节范围 `0..=255`（`load_tiktoken` 要求基础字节使用恒等 rank `0..=255`）。
- `decode(...)` 会静默跳过未知的 token ID。
- 若解码后的字节不是合法 UTF-8，`decode_to_string(...)` 会抛出 `UnicodeDecodeError`。
- 再次调用 `train(...)` 或 `train_arrow(...)` 会替换此前学到的合并规则，同时保留基础字节词表和已配置的特殊 token。
- `train(...)` / `train_arrow(...)` 结束后会清空并释放训练期临时缓冲区；重叠片段（如 `"aaa"` / `"aaaaa"`）按确定性的从左到右顺序合并。
- 分块频次与相邻对计数使用 `u64`，避免超大语料下发生 `u32` 溢出。

## 为什么更快

与朴素 BPE 实现相比，`fast-bpe-rs` 在训练阶段避免每轮重复扫描语料，并在推理阶段按需惰性构建零额外依赖的编解码索引。

| 瓶颈 | 朴素实现 | `fast-bpe-rs` |
| --- | --- | --- |
| 查找最高频相邻对（训练） | 每轮重新统计或扫描 | 使用频率桶维护当前最优候选对 |
| 应用合并（训练） | 重写整个 token 数组 | 在稀疏链表结构中原地拼接（splice） |
| 更新相邻对频次（训练） | 从头重建所有计数 | 仅更新受本次合并影响的相邻对 |
| 重复分块（训练） | 逐份独立处理 | 对分块去重并按出现频次加权 |
| 初始统计（训练） | 通常为串行 | 使用 Rayon 并行统计 |
| 编码（推理） | 每次正则匹配堆分配 + `O(L²)` 重扫 | 流式正则切分 + 惰性整块查表、双字节对查表、短片段栈合并循环及仅含前缀的 DAT `O(L)` 回溯（非规范/稀疏词表自动回退到 `O(L log L)` 堆合并） |
| 解码（推理） | 逐 token 哈希查表 + 未预分配收集 | 惰性连续字节 arena + 稠密 span 表（超大稀疏特殊 token ID 自动走稀疏回退） |

整体而言，训练复杂度为 `O(N)` 初始化加上每次学到合并后的局部 `O(k)` 更新；推理索引通过 `OnceLock` 惰性初始化，使 `train()` / `train_arrow()` 零额外开销。

## 对比

与常见 BPE 库的功能对比（基于 `fast-bpe-rs` `main` / 即将发布的 `v0.7.0`）：

| 库 | 协议 | 主要语言 | BPE 训练 | 零拷贝 PyArrow 输入 | 保存/加载或导出 | 适用场景 |
| --- | --- | --- | --- | --- | --- | --- |
| **fast-bpe-rs**（`v0.7.0` 准备中） | Apache-2.0 | Rust（PyO3 提供 Python 绑定） | 支持（字节级，Rayon 并行） | 支持（`train_arrow`，`Array` / `ChunkedArray`） | 支持（JSON `save`/`load`、`.tiktoken` base64、`get_mergeable_ranks`） | 从 Python 字符串或 PyArrow 数组进行字节级 BPE 训练并导出到 `tiktoken` |
| [openai/tiktoken](https://github.com/openai/tiktoken) | MIT | Rust + Python | 不支持（公开 API 仅推理） | 不支持 | 支持加载 `.tiktoken` / `mergeable_ranks` | 使用 OpenAI 或已导出 `mergeable_ranks` 词表的高速推理 |
| [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 | Rust（Python、Node.js、WASM） | `0.23`：支持（另含 WordPiece、Unigram、WordLevel）；`v1.0.x`：暂未提供 Python 训练（需锁定 `0.23` 训练，再在 `v1` 中加载保存的 `tokenizer.json`；Rust 需使用不稳定的 `tk-train` crate；JS 训练尚未确定） | 不支持（`0.23` 接受文件或 Python 字符串迭代器） | 支持（`tokenizer.json`；通过 `from_file` 加载独立的 `vocab.json`/`merges.txt` 仅限 `0.23`；`v1` 使用 `tokenizer.json` 或向 Python 模型构造函数传入 vocab/merges） | 完整分词流水线及 Hugging Face 生态 |
| [karpathy/rustbpe](https://github.com/karpathy/rustbpe) | MIT | Rust（PyO3 提供 Python 绑定） | 支持（字节级，Rayon 并行） | 不支持（Python 字符串迭代器） | 支持（`get_mergeable_ranks` / `get_pattern`，可导出至 `tiktoken`） | 训练 GPT 风格 BPE 分词器并直接导出到 `tiktoken` |
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | MIT | Python | 支持（字节级，单线程） | 不支持 | 支持（`.model` / `.vocab` 文件） | 纯 Python 环境下学习、阅读与实验 BPE |
| [github/rust-gems](https://github.com/github/rust-gems)（`bpe`） | MIT | Rust | 不支持（推理 / 分块） | 不支持 | 支持（`serde` 序列化/反序列化） | 纯 Rust 环境的 BPE 编码、计数与文档分块 |

## 基准测试

正式对比基准在公共 GitHub Actions `ubuntu-latest`（4 CPU、15.6 GiB RAM）上通过 [`.github/workflows/benchmark.yml`](.github/workflows/benchmark.yml) 运行——详见 [workflow run `51873401053`](https://github.com/zhixiangli/fast-bpe-rs/actions/runs/51873401053)（`wikitext-103-raw-v1`，词表 `32768`，1 轮预热 + 3 轮交错计时，共享词表推理均已验证逐 token ID 严格一致）。完整脚本与公平性说明见 [`benchmarks/README.md`](benchmarks/README.md)（[`bench_train.py`](benchmarks/bench_train.py)、[`bench_encode.py`](benchmarks/bench_encode.py)、[`benchmarks/rust-compare/`](benchmarks/rust-compare/)），另有纯 Rust Criterion 微基准 [`benches/bpe_bench.rs`](benches/bpe_bench.rs)。

### 训练（`wikitext-103-raw-v1`，1,165,029 条文档，539.30 MB UTF-8，词表 `32768`）

运行器：`AMD EPYC 9V45`（4 CPU），Python 3.12.16。

| 库 | 版本 | 输入 / 模式 | 中位数耗时 (s) | 吞吐量 (MB/s) | 峰值 RSS (MiB) | 相对耗时 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **`fast-bpe-rs`**（`train_arrow`） | `0.7.0` | arrow-ipc (Utf8) | **10.85** | **49.72** | **1183.2** | **1.00× (#1)** |
| **`fast-bpe-rs`**（`train`） | `0.7.0` | python `list[str]` | **11.29** | **47.75** | 1523.9 | 1.04× |
| `rustbpe` | `0.1.0` | python `list[str]` | 17.16 | 31.42 | 1269.5 | 1.58× |
| `tokenizers` | `0.23.3` | python `list[str]` | 33.23 | 16.23 | 1531.8 | 3.06× |

在小规模训练切片（`wikitext-2-raw-v1`，200 条文档，词表 `1024`，`AMD EPYC 9V74`）上，`fast-bpe-rs` 同样位列 **#1**（**`0.0115 s`**，对比 `rustbpe` `0.0136 s` [`1.18×`]、`tokenizers` `0.0311 s` [`2.70×`]、`minbpe` `9.3644 s` [`814×`]）。

### Python 推理（`wikitext-103-raw-v1` 测试集，2,891 条文档，1.29 MB UTF-8，词表 `32768`）

运行器：`AMD EPYC 9V45`（4 CPU），Python 3.12.16。`fast-bpe-rs` 在**全部 4 项 Python 推理测试中均为 #1**，且拥有**最低峰值 RSS（`66.4 MiB`）**。

| 操作 | **`fast-bpe-rs` `0.7.0`** | `tiktoken` `0.14.0` | `rustbpe` `0.1.0` | `tokenizers` `0.23.3` | 相对第 2 名加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `encode`（2,891 条文档） | **0.0516 s**（`24.93 MB/s`） | 0.0570 s | 0.1044 s | 0.2415 s | **1.10×**（`tiktoken`） |
| `encode_long`（单条 1.29 MB） | **0.0425 s**（`30.37 MB/s`） | 0.0540 s | 0.0955 s | 0.4454 s | **1.27×**（`tiktoken`） |
| `encode_batch`（2,891 条，并行） | **0.0236 s**（`54.49 MB/s`） | 0.0645 s | 0.0475 s | 0.1233 s | **2.01×**（`rustbpe`）/ **2.73×**（`tiktoken`） |
| `decode`（2,891 条 → `str`） | **0.0054 s**（`237.91 MB/s`） | 0.0095 s | 7.3939 s | 0.0288 s | **1.76×**（`tiktoken`） |
| 峰值 RSS (MiB) | **66.4** | 68.4 | 1273.0* | 262.4 | — |

*\*`rustbpe` 不支持加载外部词表，因此在未计时的准备阶段于同一训练集上自行训练（峰值 RSS 包含该过程），且已验证 token ID 完全一致。在包含 `minbpe` 的 200 条文档切片（`0.10 MB`）上，`fast-bpe-rs` 在 `encode`（`0.0039 s` vs. `tiktoken` `0.0042 s`、`minbpe` `0.1406 s`）、`encode_batch`（`0.0017 s` vs. `tiktoken` `0.0043 s`、`minbpe` `0.1424 s`）和 `decode`（`0.0005 s` vs. `tiktoken` `0.0007 s`、`minbpe` `0.0013 s`）上均排名 #1。*

### 纯 Rust 推理（`wikitext-103-raw-v1` 测试集，2,891 条文档，1.29 MB UTF-8，词表 `32768`）

运行器：`Intel Xeon Platinum 8573C`（4 CPU），`rustc 1.101.0`，两个 crate 均使用 **Rust 默认系统分配器**（未启用 `mimalloc`）。

| 操作 | **`fast-bpe-rs` `0.7.0`** | `rust-gems-bpe` `0.2.4` | 加速比 |
| --- | ---: | ---: | ---: |
| `encode_split`（GPT 正则 + 编码） | **0.0439 s**（`29.31 MB/s`） | 0.0513 s（`25.09 MB/s`） | **1.17× (#1)** |
| `encode_split_batch`（Rayon 并行） | **0.0232 s**（`55.54 MB/s`） | 0.0266 s（`48.34 MB/s`） | **1.15× (#1)** |
| `decode_split`（`&[u32] -> Vec<u8>`） | **0.0029 s**（`447.03 MB/s`） | 0.0036 s（`362.52 MB/s`） | **1.23× (#1)** |

*公平性说明：`fast-bpe-rs` 的 Python wheel 默认启用 `mimalloc` v3（与 PyPI 发布包一致），纯 Rust `rust-compare` 双方均使用默认分配器。在未切分的原始文本测试（`encode_raw`）中，`fast-bpe-rs` 对所有正则统一经由 `fancy-regex` 执行（`(?s).+`，不做特定正则捷径），耗时 `0.0264 s`，对比无正则的 `rust-gems-bpe` `encode_via_backtracking(&[u8])`（`0.0241 s`，`1.10×`）。详见 [`benchmarks/README.md`](benchmarks/README.md)。*

## 不适用场景与局限

- **`load_tiktoken` 要求基础字节使用恒等 rank `0..=255`。** 对单字节范围做了重排的词表（如 `cl100k_base`）会以格式错误拒绝。
- **暂不支持流式 Arrow / Parquet 训练。** 输入的 `Array` / `ChunkedArray` 列需能放入内存；`RecordBatchReader` 流式支持计划在后续版本提供。
- **不支持 WordPiece、Unigram 或 SentencePiece。** 仅实现字节级 BPE。

## 常见问题（FAQ）

### 是否支持导出到 `tiktoken`？

支持。可直接将 `bpe.get_mergeable_ranks()` 与 `bpe.special_tokens()` 传入 `tiktoken.Encoding(...)`，或使用 `bpe.save_tiktoken(path)` / `BPE.load_tiktoken(path, ...)` 读写标准 base64 `.tiktoken` 行格式。如需保存完整分词器状态（包含 `split_pattern` 与 `special_tokens`），请使用 `bpe.save(path)` / `BPE.load(path)`。

### 可以从 PyArrow 或 Parquet 训练吗？

对于内存中的 PyArrow 字符串列可以。安装 `fast-bpe-rs[arrow]` 后，可将 `string`、`large_string` 或 `string_view` 类型的 PyArrow `Array` 或 `ChunkedArray` 传入 `train_arrow(vocab_size, arrow_data)`。对于 Parquet 文件，可先通过 `pyarrow.parquet.read_table(path, columns=["text"])["text"]` 读取文本列再传入 `train_arrow(...)`。目前暂不支持流式 `RecordBatchReader` 输入。

### 为什么导入名是 `fast_bpe_rs`？

Python 模块名不能包含连字符。该包在 PyPI 和 crates.io 上的发布名为 `fast-bpe-rs`，而可导入的 Python 模块名和 Rust crate 名为 `fast_bpe_rs`。

### `r"\S+"` 会保留空格吗？

不会。`fast-bpe-rs` 只会编码 `split_pattern` 匹配到的子串，因此使用 `r"\S+"` 时，所有未被匹配的字符（包括空格、制表符和换行符）都会被静默丢弃。例如，用 `BPE(r"\S+")` 编码 `"go stop go"` 后解码会得到 `b'gostopgo'`。如需无损往返编码，请使用同时匹配空白字符的正则（例如 `r"(?s).+"` 或上方的 GPT 风格正则）。

### 特殊 token ID 是如何工作的？

构造 `BPE` 时传入 `{token: token_id}` 映射。每个 ID 必须唯一且 `>= 256`，以保证 `0..=255` 留给原始字节。训练时，新学到的合并规则会按顺序从 `256` 分配到 `vocab_size - 1`，并自动跳过已预留的特殊 token ID。特殊 token 按字面量匹配（最长匹配优先），保持你指定的精确 ID，且不会与相邻文本或彼此合并。

## 仓库说明

本仓库还包含：

- `python/tests/`：Python 绑定与一致性测试
- `python/train_hf_dataset.py`：在若干受支持的 Hugging Face 数据集上测量训练耗时的脚本

## 链接与许可协议

- PyPI：[https://pypi.org/project/fast-bpe-rs/](https://pypi.org/project/fast-bpe-rs/)
- crates.io：[https://crates.io/crates/fast-bpe-rs](https://crates.io/crates/fast-bpe-rs)
- docs.rs：[https://docs.rs/fast-bpe-rs](https://docs.rs/fast-bpe-rs)
- 贡献指南：[CONTRIBUTING.md](CONTRIBUTING.md)
- 更新日志：[CHANGELOG.md](CHANGELOG.md)
- 作者 / 更多项目：[https://github.com/zhixiangli](https://github.com/zhixiangli)
- 许可协议：[Apache-2.0](LICENSE)
