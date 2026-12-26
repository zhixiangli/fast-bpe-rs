use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bpe::byte_pair_encoding::{BytePairEncoding, find_hash_factor_for_dictionary};
use fancy_regex::Regex;
use fast_bpe_rs::BPE;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

const FAST_BPE_VERSION: &str = env!("BENCH_FAST_BPE_VERSION");
const BPE_CRATE_VERSION: &str = env!("BENCH_BPE_CRATE_VERSION");
const RUSTC_VERSION: &str = env!("BENCH_RUSTC_VERSION");
const OP_ORDER: [&str; 4] = [
    "encode_raw",
    "encode_split",
    "encode_split_batch",
    "decode_split",
];

#[derive(Debug, Clone)]
struct Args {
    tiktoken: PathBuf,
    corpus_jsonl: PathBuf,
    pattern: String,
    runs: usize,
    warmup: usize,
    threads: Option<usize>,
    parity_docs: usize,
    dataset: String,
    label: Option<String>,
    output_json: Option<PathBuf>,
    output_markdown: Option<PathBuf>,
    measure_rss: Option<String>,
}

#[derive(Debug, Serialize)]
struct Metadata {
    timestamp_utc: String,
    suite: String,
    dataset: String,
    vocab_size: usize,
    runs: usize,
    warmup: usize,
    interleaved: bool,
    max_docs: Option<usize>,
    threads_requested: Option<usize>,
    rayon_num_threads: Option<String>,
    tokenizers_parallelism: Option<String>,
    label: Option<String>,
    split_pattern: String,
    os: String,
    arch: String,
    cpu_model: String,
    cpu_count: usize,
    ram_gb: Option<f64>,
    python_version: Option<String>,
    rust_version: String,
    git_sha: Option<String>,
    run_url: Option<String>,
    parity_docs: usize,
}

#[derive(Debug, Serialize)]
struct CorpusInfo {
    doc_count: usize,
    total_bytes: usize,
}

#[derive(Debug, Serialize)]
struct OperationReport {
    doc_count: usize,
    total_bytes: usize,
    results: Vec<ResultRow>,
}

#[derive(Debug, Serialize)]
struct ResultRow {
    library: String,
    status: String,
    version: Option<String>,
    reason: Option<String>,
    input_format: Option<String>,
    notes: Option<String>,
    runs_s: Option<Vec<f64>>,
    median_s: Option<f64>,
    min_s: Option<f64>,
    max_s: Option<f64>,
    throughput_mb_s: Option<f64>,
    peak_rss_mb_median: Option<f64>,
}

#[derive(Debug, Serialize)]
struct NotApplicableRow {
    library: String,
    status: String,
    reason: String,
}

#[derive(Debug, Serialize)]
struct Report {
    metadata: Metadata,
    corpus: CorpusInfo,
    operations: BTreeMap<String, OperationReport>,
    not_applicable: Vec<NotApplicableRow>,
}

fn parse_args() -> Result<Args, String> {
    let mut tiktoken: Option<PathBuf> = None;
    let mut corpus_jsonl: Option<PathBuf> = None;
    let mut pattern = BPE::DEFAULT_SPLIT_PATTERN.to_owned();
    let mut runs: usize = 5;
    let mut warmup: usize = 1;
    let mut threads: Option<usize> = None;
    let mut parity_docs: usize = 64;
    let mut dataset = "unknown".to_owned();
    let mut label: Option<String> = None;
    let mut output_json: Option<PathBuf> = None;
    let mut output_markdown: Option<PathBuf> = None;
    let mut measure_rss: Option<String> = None;

    let mut it = env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut need_val = |name: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {name}"))
        };
        match flag.as_str() {
            "--tiktoken" => tiktoken = Some(PathBuf::from(need_val("--tiktoken")?)),
            "--corpus-jsonl" => corpus_jsonl = Some(PathBuf::from(need_val("--corpus-jsonl")?)),
            "--pattern" => pattern = need_val("--pattern")?,
            "--runs" => {
                runs = need_val("--runs")?
                    .parse()
                    .map_err(|e| format!("invalid --runs: {e}"))?;
                if runs == 0 {
                    return Err("--runs must be > 0".to_owned());
                }
            }
            "--warmup" => {
                warmup = need_val("--warmup")?
                    .parse()
                    .map_err(|e| format!("invalid --warmup: {e}"))?;
            }
            "--threads" => {
                let n: usize = need_val("--threads")?
                    .parse()
                    .map_err(|e| format!("invalid --threads: {e}"))?;
                if n == 0 {
                    return Err("--threads must be > 0".to_owned());
                }
                threads = Some(n);
            }
            "--parity-docs" => {
                parity_docs = need_val("--parity-docs")?
                    .parse()
                    .map_err(|e| format!("invalid --parity-docs: {e}"))?;
            }
            "--dataset" => dataset = need_val("--dataset")?,
            "--label" => label = Some(need_val("--label")?),
            "--output-json" => output_json = Some(PathBuf::from(need_val("--output-json")?)),
            "--output-markdown" => {
                output_markdown = Some(PathBuf::from(need_val("--output-markdown")?))
            }
            "--measure-rss" => measure_rss = Some(need_val("--measure-rss")?),
            "-h" | "--help" => {
                println!(
                    "Usage: rust-compare --tiktoken PATH --corpus-jsonl PATH \
                     [--pattern STR] [--runs N] [--warmup N] [--threads N] \
                     [--parity-docs N] [--dataset STR] [--label STR] \
                     [--output-json PATH] [--output-markdown PATH]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(Args {
        tiktoken: tiktoken.ok_or_else(|| "--tiktoken is required".to_owned())?,
        corpus_jsonl: corpus_jsonl.ok_or_else(|| "--corpus-jsonl is required".to_owned())?,
        pattern,
        runs,
        warmup,
        threads,
        parity_docs,
        dataset,
        label,
        output_json,
        output_markdown,
        measure_rss,
    })
}

fn parse_tiktoken_tokens(contents: &str) -> Result<Vec<Vec<u8>>, String> {
    let mut entries: Vec<(usize, Vec<u8>)> = Vec::new();
    for (idx, line) in contents.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_ascii_whitespace();
        let (Some(b64), Some(rank_str), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(format!("line {}: expected '<base64> <rank>'", idx + 1));
        };
        let bytes = STANDARD
            .decode(b64)
            .map_err(|e| format!("line {}: invalid base64: {e}", idx + 1))?;
        let rank: usize = rank_str
            .parse()
            .map_err(|e| format!("line {}: invalid rank: {e}", idx + 1))?;
        entries.push((rank, bytes));
    }
    entries.sort_unstable_by_key(|(rank, _)| *rank);
    let mut tokens = Vec::with_capacity(entries.len());
    for (expected, (rank, bytes)) in entries.into_iter().enumerate() {
        if rank != expected {
            return Err(format!(
                "non-contiguous tiktoken rank: expected {expected}, got {rank}"
            ));
        }
        tokens.push(bytes);
    }
    Ok(tokens)
}

fn load_jsonl(path: &Path) -> Result<Vec<String>, String> {
    let file = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut docs = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read line {}: {e}", idx + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let doc: String =
            serde_json::from_str(&line).map_err(|e| format!("json line {}: {e}", idx + 1))?;
        docs.push(doc);
    }
    Ok(docs)
}

fn gems_encode_split(gems: &BytePairEncoding, re: &Regex, doc: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for m in re.find_iter(doc) {
        let piece = m.expect("split regex evaluation should succeed").as_str();
        out.extend(gems.encode_via_backtracking(piece.as_bytes()));
    }
    out
}

fn check_id_parity(docs: &[String], expected: &[Vec<u32>], actual: &[Vec<u32>]) -> Option<String> {
    let limit = docs.len().min(expected.len()).min(actual.len());
    for idx in 0..limit {
        if expected[idx] != actual[idx] {
            let exp_prefix: Vec<u32> = expected[idx].iter().copied().take(6).collect();
            let got_prefix: Vec<u32> = actual[idx].iter().copied().take(6).collect();
            return Some(format!(
                "doc {idx} token IDs differ (expected len {} {exp_prefix:?}, got len {} {got_prefix:?})",
                expected[idx].len(),
                actual[idx].len()
            ));
        }
    }
    None
}

fn check_decode_parity(docs: &[String], decoded: &[Vec<u8>]) -> Option<String> {
    let limit = docs.len().min(decoded.len());
    for idx in 0..limit {
        if decoded[idx] != docs[idx].as_bytes() {
            return Some(format!(
                "doc {idx} decode round-trip failed (expected len {}, got len {})",
                docs[idx].len(),
                decoded[idx].len()
            ));
        }
    }
    None
}

fn peak_rss_mb() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        let mut best_kib = 0.0_f64;
        for line in status.lines() {
            if line.starts_with("VmHWM:") || line.starts_with("VmRSS:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if let Some(val) = parts.get(1).and_then(|s| s.parse::<f64>().ok()) {
                    best_kib = best_kib.max(val);
                }
            }
        }
        if best_kib > 0.0 {
            Some(best_kib / 1024.0)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn spawn_measure_rss(args: &Args, target: &str) -> Option<f64> {
    let exe = env::current_exe().ok()?;
    let mut cmd = Command::new(exe);
    cmd.arg("--tiktoken")
        .arg(&args.tiktoken)
        .arg("--corpus-jsonl")
        .arg(&args.corpus_jsonl)
        .arg("--pattern")
        .arg(&args.pattern)
        .arg("--measure-rss")
        .arg(target);
    if let Some(t) = args.threads {
        cmd.arg("--threads").arg(t.to_string());
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout)
        .ok()?
        .trim()
        .parse::<f64>()
        .ok()
}

fn run_measure_rss(args: &Args, target: &str) -> Result<(), String> {
    let docs = load_jsonl(&args.corpus_jsonl)?;
    match target {
        "fast-bpe-rs" => {
            let fast_raw =
                BPE::load_tiktoken(&args.tiktoken, Some("(?s).+"), None::<Vec<(&str, u32)>>)
                    .map_err(|e| format!("load fast_raw: {e}"))?;
            let fast_split = BPE::load_tiktoken(
                &args.tiktoken,
                Some(&args.pattern),
                None::<Vec<(&str, u32)>>,
            )
            .map_err(|e| format!("load fast_split: {e}"))?;
            let mut checksum = 0usize;
            for d in &docs {
                checksum += black_box(fast_raw.encode_ordinary(black_box(d))).len();
            }
            let batch = black_box(fast_split.encode_ordinary_batch(black_box(&docs)));
            for ids in &batch {
                checksum += black_box(fast_split.decode(ids.iter().copied())).len();
            }
            black_box(checksum);
        }
        "rust-gems-bpe" => {
            let raw_text =
                fs::read_to_string(&args.tiktoken).map_err(|e| format!("read tiktoken: {e}"))?;
            let tokens = parse_tiktoken_tokens(&raw_text)?;
            let factor = find_hash_factor_for_dictionary(tokens.iter().cloned());
            let gems = BytePairEncoding::from_dictionary(tokens, Some(factor));
            let re = Regex::new(&args.pattern).map_err(|e| format!("compile regex: {e}"))?;
            let mut checksum = 0usize;
            for d in &docs {
                checksum += black_box(gems.encode_via_backtracking(black_box(d.as_bytes()))).len();
            }
            let batch: Vec<Vec<u32>> = docs
                .par_iter()
                .map(|d| gems_encode_split(&gems, &re, d))
                .collect();
            for ids in &batch {
                checksum += black_box(gems.decode_tokens(black_box(ids))).len();
            }
            black_box(checksum);
        }
        other => return Err(format!("unknown --measure-rss target: {other}")),
    }
    if let Some(rss) = peak_rss_mb() {
        println!("{rss:.3}");
    }
    Ok(())
}

fn time_pair<F0, F1>(warmup: usize, runs: usize, mut f0: F0, mut f1: F1) -> (Vec<f64>, Vec<f64>)
where
    F0: FnMut() -> usize,
    F1: FnMut() -> usize,
{
    for _ in 0..warmup {
        black_box(f0());
        black_box(f1());
    }
    let mut d0 = Vec::with_capacity(runs);
    let mut d1 = Vec::with_capacity(runs);
    for round in 0..runs {
        if round % 2 == 0 {
            let t0 = Instant::now();
            black_box(f0());
            d0.push(t0.elapsed().as_secs_f64());

            let t1 = Instant::now();
            black_box(f1());
            d1.push(t1.elapsed().as_secs_f64());
        } else {
            let t1 = Instant::now();
            black_box(f1());
            d1.push(t1.elapsed().as_secs_f64());

            let t0 = Instant::now();
            black_box(f0());
            d0.push(t0.elapsed().as_secs_f64());
        }
    }
    (d0, d1)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n.is_multiple_of(2) {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    }
}

fn ok_row(
    library: &str,
    version: &str,
    input_format: &str,
    notes: &str,
    runs_s: Vec<f64>,
    total_bytes: usize,
    rss: Option<f64>,
) -> ResultRow {
    let med = median(&runs_s);
    let min = runs_s.iter().copied().fold(f64::INFINITY, f64::min);
    let max = runs_s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let throughput = if med > 0.0 {
        (total_bytes as f64 / 1_000_000.0) / med
    } else {
        0.0
    };
    ResultRow {
        library: library.to_owned(),
        status: "ok".to_owned(),
        version: Some(version.to_owned()),
        reason: None,
        input_format: Some(input_format.to_owned()),
        notes: Some(notes.to_owned()),
        runs_s: Some(runs_s),
        median_s: Some(med),
        min_s: Some(min),
        max_s: Some(max),
        throughput_mb_s: Some(throughput),
        peak_rss_mb_median: rss,
    }
}

fn failed_row(library: &str, version: &str, status: &str, reason: String) -> ResultRow {
    ResultRow {
        library: library.to_owned(),
        status: status.to_owned(),
        version: Some(version.to_owned()),
        reason: Some(reason),
        input_format: None,
        notes: None,
        runs_s: None,
        median_s: None,
        min_s: None,
        max_s: None,
        throughput_mb_s: None,
        peak_rss_mb_median: None,
    }
}

fn read_cpu_model() -> String {
    #[cfg(target_os = "linux")]
    if let Ok(text) = fs::read_to_string("/proc/cpuinfo") {
        for line in text.lines() {
            if line.to_ascii_lowercase().starts_with("model name")
                && let Some((_, val)) = line.split_once(':')
            {
                return val.trim().to_owned();
            }
        }
    }
    env::consts::ARCH.to_owned()
}

fn read_ram_gb() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let text = fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            if line.starts_with("MemTotal:") {
                let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
                return Some((kib / (1024.0 * 1024.0) * 100.0).round() / 100.0);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn cmd_stdout(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    if s.is_empty() { None } else { Some(s) }
}

fn render_markdown(report: &Report) -> String {
    let m = &report.metadata;
    let c = &report.corpus;
    let threads_desc = m
        .threads_requested
        .map_or_else(|| "default".to_owned(), |n| n.to_string());
    let rayon_desc = m.rayon_num_threads.as_deref().unwrap_or("default");
    let mut out = String::new();
    out.push_str(&format!(
        "## BPE Inference Benchmark — Rust (`{}`, vocab `{}`)\n\n",
        m.dataset, m.vocab_size
    ));
    out.push_str(&format!(
        "- **Corpus:** {} docs, {:.2} MB UTF-8\n",
        c.doc_count,
        c.total_bytes as f64 / 1_000_000.0
    ));
    out.push_str(&format!(
        "- **Runs:** {} (warmup: {}; interleaved: yes; threads: {threads_desc}, `RAYON_NUM_THREADS={rayon_desc}`)\n",
        m.runs, m.warmup
    ));
    out.push_str(&format!(
        "- **Environment:** {} | {} ({} CPUs) | RAM: {} GiB | {}\n",
        m.os,
        m.cpu_model,
        m.cpu_count,
        m.ram_gb
            .map_or_else(|| "unknown".to_owned(), |v| format!("{v:.2}")),
        m.rust_version
    ));
    out.push_str(&format!(
        "- **Commit:** `{}`\n",
        m.git_sha.as_deref().unwrap_or("unknown")
    ));
    out.push_str(&format!("- **Timestamp (UTC):** `{}`\n", m.timestamp_utc));
    if let Some(ref lbl) = m.label {
        out.push_str(&format!("- **Label:** {lbl}\n"));
    }
    if let Some(ref url) = m.run_url {
        out.push_str(&format!("- **Workflow run:** {url}\n"));
    }
    out.push_str("- **Allocator:** both crates compiled with the default Rust system allocator (no `mimalloc`). Peak RSS measured via isolated `--measure-rss` self-spawn (`max(VmHWM, VmRSS)` on Linux).\n");

    let mut non_ok: Vec<(Option<&str>, String, String, String)> = Vec::new();
    for op_name in OP_ORDER {
        let Some(op) = report.operations.get(op_name) else {
            continue;
        };
        out.push_str(&format!(
            "\n### Operation: `{op_name}` ({} docs, {:.2} MB)\n\n",
            op.doc_count,
            op.total_bytes as f64 / 1_000_000.0
        ));
        out.push_str("| Library | Version | Input / Mode | Median (s) | Min (s) | Max (s) | Throughput (MB/s) | Peak RSS (MiB) | Relative | Notes |\n");
        out.push_str("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n");
        let mut ok_rows: Vec<&ResultRow> = op.results.iter().filter(|r| r.status == "ok").collect();
        ok_rows.sort_by(|a, b| a.median_s.unwrap().total_cmp(&b.median_s.unwrap()));
        let fastest = ok_rows.first().and_then(|r| r.median_s);
        for row in ok_rows {
            let med = row.median_s.unwrap();
            let rel = match fastest {
                Some(f) if f > 0.0 => format!("{:.2}x", med / f),
                _ => "-".to_owned(),
            };
            let rss = row
                .peak_rss_mb_median
                .map_or_else(|| "-".to_owned(), |v| format!("{v:.1}"));
            out.push_str(&format!(
                "| `{}` | `{}` | {} | {:.4} | {:.4} | {:.4} | {:.2} | {} | {} | {} |\n",
                row.library,
                row.version.as_deref().unwrap_or("unknown"),
                row.input_format.as_deref().unwrap_or("-"),
                med,
                row.min_s.unwrap(),
                row.max_s.unwrap(),
                row.throughput_mb_s.unwrap(),
                rss,
                rel,
                row.notes.as_deref().unwrap_or("-"),
            ));
        }
        for row in op.results.iter().filter(|r| r.status != "ok") {
            non_ok.push((
                Some(op_name),
                row.status.clone(),
                row.library.clone(),
                row.reason
                    .clone()
                    .unwrap_or_else(|| "unavailable".to_owned()),
            ));
        }
    }
    for row in &report.not_applicable {
        non_ok.push((
            None,
            row.status.clone(),
            row.library.clone(),
            row.reason.clone(),
        ));
    }
    if !non_ok.is_empty() {
        out.push_str("\n### Skipped / Not applicable / Failed\n\n");
        for (op, status, lib, reason) in non_ok {
            if let Some(op_name) = op {
                out.push_str(&format!("- `[{status}]` `{lib}` ({op_name}): {reason}\n"));
            } else {
                out.push_str(&format!("- `[{status}]` `{lib}`: {reason}\n"));
            }
        }
    }
    out
}

fn build_report(args: &Args) -> Result<(Report, bool), String> {
    if let Some(n) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .map_err(|e| format!("configure rayon threads: {e}"))?;
    }

    let docs = load_jsonl(&args.corpus_jsonl)?;
    let doc_count = docs.len();
    let total_bytes: usize = docs.iter().map(String::len).sum();
    let parity_n = args.parity_docs.min(doc_count);

    let raw_tiktoken =
        fs::read_to_string(&args.tiktoken).map_err(|e| format!("read tiktoken: {e}"))?;
    let tokens = parse_tiktoken_tokens(&raw_tiktoken)?;
    let vocab_size = tokens.len();

    let fast_raw = BPE::load_tiktoken(&args.tiktoken, Some("(?s).+"), None::<Vec<(&str, u32)>>)
        .map_err(|e| format!("load fast_raw: {e}"))?;
    let fast_split = BPE::load_tiktoken(
        &args.tiktoken,
        Some(&args.pattern),
        None::<Vec<(&str, u32)>>,
    )
    .map_err(|e| format!("load fast_split: {e}"))?;
    let factor = find_hash_factor_for_dictionary(tokens.iter().cloned());
    let gems = BytePairEncoding::from_dictionary(tokens, Some(factor));
    let split_re = Regex::new(&args.pattern).map_err(|e| format!("compile regex: {e}"))?;

    let fast_rss = spawn_measure_rss(args, "fast-bpe-rs");
    let gems_rss = spawn_measure_rss(args, "rust-gems-bpe");

    let mut operations = BTreeMap::new();
    let mut fast_bpe_failed = false;

    // 1. encode_raw
    let exp_raw: Vec<Vec<u32>> = docs[..parity_n]
        .iter()
        .map(|d| fast_raw.encode_ordinary(d))
        .collect();
    let got_raw: Vec<Vec<u32>> = docs[..parity_n]
        .iter()
        .map(|d| gems.encode_via_backtracking(d.as_bytes()))
        .collect();
    let raw_mismatch = check_id_parity(&docs[..parity_n], &exp_raw, &got_raw);
    let raw_rows = if let Some(reason) = raw_mismatch {
        vec![failed_row(
            "rust-gems-bpe",
            BPE_CRATE_VERSION,
            "parity_mismatch",
            reason,
        )]
    } else {
        let (d_fast, d_gems) = time_pair(
            args.warmup,
            args.runs,
            || {
                let mut sum = 0usize;
                for d in &docs {
                    sum += black_box(fast_raw.encode_ordinary(black_box(d))).len();
                }
                sum
            },
            || {
                let mut sum = 0usize;
                for d in &docs {
                    sum += black_box(gems.encode_via_backtracking(black_box(d.as_bytes()))).len();
                }
                sum
            },
        );
        vec![
            ok_row(
                "fast-bpe-rs",
                FAST_BPE_VERSION,
                "raw &str",
                "pattern (?s).+; whole-piece lookup + DAT backtracking; default allocator",
                d_fast,
                total_bytes,
                fast_rss,
            ),
            ok_row(
                "rust-gems-bpe",
                BPE_CRATE_VERSION,
                "raw &[u8]",
                "encode_via_backtracking; default allocator",
                d_gems,
                total_bytes,
                gems_rss,
            ),
        ]
    };
    operations.insert(
        "encode_raw".to_owned(),
        OperationReport {
            doc_count,
            total_bytes,
            results: raw_rows,
        },
    );

    // 2. encode_split
    let exp_split: Vec<Vec<u32>> = docs[..parity_n]
        .iter()
        .map(|d| fast_split.encode_ordinary(d))
        .collect();
    let got_split: Vec<Vec<u32>> = docs[..parity_n]
        .iter()
        .map(|d| gems_encode_split(&gems, &split_re, d))
        .collect();
    let split_mismatch = check_id_parity(&docs[..parity_n], &exp_split, &got_split);
    let split_rows = if let Some(reason) = split_mismatch.clone() {
        vec![failed_row(
            "rust-gems-bpe",
            BPE_CRATE_VERSION,
            "parity_mismatch",
            reason,
        )]
    } else {
        let (d_fast, d_gems) = time_pair(
            args.warmup,
            args.runs,
            || {
                let mut sum = 0usize;
                for d in &docs {
                    sum += black_box(fast_split.encode_ordinary(black_box(d))).len();
                }
                sum
            },
            || {
                let mut sum = 0usize;
                for d in &docs {
                    sum += black_box(gems_encode_split(&gems, &split_re, black_box(d))).len();
                }
                sum
            },
        );
        vec![
            ok_row(
                "fast-bpe-rs",
                FAST_BPE_VERSION,
                "split &str",
                "fancy-regex; whole-piece lookup + DAT backtracking; default allocator",
                d_fast,
                total_bytes,
                fast_rss,
            ),
            ok_row(
                "rust-gems-bpe",
                BPE_CRATE_VERSION,
                "split &str",
                "shared fancy-regex + encode_via_backtracking; default allocator",
                d_gems,
                total_bytes,
                gems_rss,
            ),
        ]
    };
    operations.insert(
        "encode_split".to_owned(),
        OperationReport {
            doc_count,
            total_bytes,
            results: split_rows,
        },
    );

    // 3. encode_split_batch
    let exp_batch = fast_split.encode_ordinary_batch(&docs[..parity_n]);
    let got_batch: Vec<Vec<u32>> = docs[..parity_n]
        .par_iter()
        .map(|d| gems_encode_split(&gems, &split_re, d))
        .collect();
    let batch_mismatch = check_id_parity(&docs[..parity_n], &exp_batch, &got_batch);
    let batch_rows = if let Some(reason) = batch_mismatch {
        vec![failed_row(
            "rust-gems-bpe",
            BPE_CRATE_VERSION,
            "parity_mismatch",
            reason,
        )]
    } else {
        let (d_fast, d_gems) = time_pair(
            args.warmup,
            args.runs,
            || {
                let res = black_box(fast_split.encode_ordinary_batch(black_box(&docs)));
                res.iter().map(Vec::len).sum()
            },
            || {
                let res: Vec<Vec<u32>> = black_box(
                    docs.par_iter()
                        .map(|d| gems_encode_split(&gems, &split_re, black_box(d)))
                        .collect(),
                );
                res.iter().map(Vec::len).sum()
            },
        );
        vec![
            ok_row(
                "fast-bpe-rs",
                FAST_BPE_VERSION,
                "batch &[String]",
                "rayon + fancy-regex; whole-piece lookup + DAT backtracking; default allocator",
                d_fast,
                total_bytes,
                fast_rss,
            ),
            ok_row(
                "rust-gems-bpe",
                BPE_CRATE_VERSION,
                "batch &[String]",
                "rayon + shared fancy-regex + encode_via_backtracking; default allocator",
                d_gems,
                total_bytes,
                gems_rss,
            ),
        ]
    };
    operations.insert(
        "encode_split_batch".to_owned(),
        OperationReport {
            doc_count,
            total_bytes,
            results: batch_rows,
        },
    );

    // 4. decode_split
    let encoded_all = fast_split.encode_ordinary_batch(&docs);
    let dec_fast: Vec<Vec<u8>> = encoded_all[..parity_n]
        .iter()
        .map(|ids| fast_split.decode(ids.iter().copied()))
        .collect();
    let dec_gems: Vec<Vec<u8>> = encoded_all[..parity_n]
        .iter()
        .map(|ids| gems.decode_tokens(ids))
        .collect();
    let mut dec_rows = Vec::new();
    let fast_dec_err = check_decode_parity(&docs[..parity_n], &dec_fast);
    let gems_dec_err = check_decode_parity(&docs[..parity_n], &dec_gems);
    if let Some(reason) = fast_dec_err {
        fast_bpe_failed = true;
        dec_rows.push(failed_row(
            "fast-bpe-rs",
            FAST_BPE_VERSION,
            "parity_mismatch",
            reason,
        ));
    }
    if let Some(reason) = gems_dec_err {
        dec_rows.push(failed_row(
            "rust-gems-bpe",
            BPE_CRATE_VERSION,
            "parity_mismatch",
            reason,
        ));
    }
    if dec_rows.is_empty() {
        let (d_fast, d_gems) = time_pair(
            args.warmup,
            args.runs,
            || {
                let mut sum = 0usize;
                for ids in &encoded_all {
                    sum += black_box(fast_split.decode(black_box(ids).iter().copied())).len();
                }
                sum
            },
            || {
                let mut sum = 0usize;
                for ids in &encoded_all {
                    sum += black_box(gems.decode_tokens(black_box(ids))).len();
                }
                sum
            },
        );
        dec_rows.push(ok_row(
            "fast-bpe-rs",
            FAST_BPE_VERSION,
            "&[u32] -> Vec<u8>",
            "default allocator",
            d_fast,
            total_bytes,
            fast_rss,
        ));
        dec_rows.push(ok_row(
            "rust-gems-bpe",
            BPE_CRATE_VERSION,
            "&[u32] -> Vec<u8>",
            "decode_tokens; default allocator",
            d_gems,
            total_bytes,
            gems_rss,
        ));
    }
    operations.insert(
        "decode_split".to_owned(),
        OperationReport {
            doc_count,
            total_bytes,
            results: dec_rows,
        },
    );

    let run_url = match (
        env::var("GITHUB_SERVER_URL").ok(),
        env::var("GITHUB_REPOSITORY").ok(),
        env::var("GITHUB_RUN_ID").ok(),
    ) {
        (Some(s), Some(r), Some(id)) => {
            Some(format!("{}/{r}/actions/runs/{id}", s.trim_end_matches('/')))
        }
        _ => None,
    };

    let metadata = Metadata {
        timestamp_utc: cmd_stdout("date", &["-u", "+%Y-%m-%dT%H:%M:%S+00:00"])
            .unwrap_or_else(|| "unknown".to_owned()),
        suite: "encode-rust".to_owned(),
        dataset: args.dataset.clone(),
        vocab_size,
        runs: args.runs,
        warmup: args.warmup,
        interleaved: true,
        max_docs: None,
        threads_requested: args.threads,
        rayon_num_threads: args
            .threads
            .map(|n| n.to_string())
            .or_else(|| env::var("RAYON_NUM_THREADS").ok()),
        tokenizers_parallelism: None,
        label: args.label.clone(),
        split_pattern: args.pattern.clone(),
        os: format!("{}-{}", env::consts::OS, env::consts::ARCH),
        arch: env::consts::ARCH.to_owned(),
        cpu_model: read_cpu_model(),
        cpu_count: std::thread::available_parallelism().map_or(1, usize::from),
        ram_gb: read_ram_gb(),
        python_version: None,
        rust_version: RUSTC_VERSION.to_owned(),
        git_sha: cmd_stdout("git", &["rev-parse", "--short=12", "HEAD"]),
        run_url,
        parity_docs: args.parity_docs,
    };

    let not_applicable = ["tiktoken", "tokenizers", "rustbpe", "minbpe"]
        .into_iter()
        .map(|lib| NotApplicableRow {
            library: lib.to_owned(),
            status: "not_applicable".to_owned(),
            reason: "benchmarked in Python harnesses".to_owned(),
        })
        .collect();

    Ok((
        Report {
            metadata,
            corpus: CorpusInfo {
                doc_count,
                total_bytes,
            },
            operations,
            not_applicable,
        },
        fast_bpe_failed,
    ))
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    if let Some(ref target) = args.measure_rss {
        if let Err(e) = run_measure_rss(&args, target) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    let (report, fast_bpe_failed) = match build_report(&args) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let markdown = render_markdown(&report);
    print!("{markdown}");

    if let Some(ref path) = args.output_json {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(e) = fs::create_dir_all(parent)
        {
            eprintln!("error creating dir for {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        let mut json = serde_json::to_string_pretty(&report).expect("serialize report");
        json.push('\n');
        if let Err(e) = fs::write(path, json) {
            eprintln!("error writing {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
    }
    if let Some(ref path) = args.output_markdown {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(e) = fs::create_dir_all(parent)
        {
            eprintln!("error creating dir for {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        if let Err(e) = fs::write(path, &markdown) {
            eprintln!("error writing {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
    }

    if fast_bpe_failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiktoken_loader_orders_ranks_and_rejects_gaps() {
        let valid = format!("{} 1\n{} 0\n", STANDARD.encode(b"b"), STANDARD.encode(b"a"));
        assert_eq!(
            parse_tiktoken_tokens(&valid).unwrap(),
            vec![b"a".to_vec(), b"b".to_vec()]
        );

        let gap = format!("{} 0\n{} 2\n", STANDARD.encode(b"a"), STANDARD.encode(b"c"));
        assert!(parse_tiktoken_tokens(&gap).is_err());
    }

    #[test]
    fn parity_between_fast_bpe_and_rust_gems_raw_split_and_decode() {
        let corpus = [
            "The quick brown fox jumps over the lazy dog. aaaaa aaaaaa",
            "Unicode: café naïve 東京 日本語 🚀✨ 1234567890",
            "Whitespace:\t  \n  indented\r\nline",
        ];
        let mut trained = BPE::new(Some(BPE::DEFAULT_SPLIT_PATTERN), None::<Vec<(&str, u32)>>)
            .expect("valid pattern");
        trained.train(290, corpus);

        let tmp = env::temp_dir().join("rust_compare_test_parity.tiktoken");
        trained.save_tiktoken(&tmp).expect("save tiktoken");
        let raw_text = fs::read_to_string(&tmp).expect("read tiktoken");
        let fast_raw =
            BPE::load_tiktoken(&tmp, Some("(?s).+"), None::<Vec<(&str, u32)>>).expect("load raw");
        let _ = fs::remove_file(&tmp);

        let tokens = parse_tiktoken_tokens(&raw_text).expect("parse tiktoken");
        let factor = find_hash_factor_for_dictionary(tokens.iter().cloned());
        let gems = BytePairEncoding::from_dictionary(tokens, Some(factor));
        let re = Regex::new(BPE::DEFAULT_SPLIT_PATTERN).unwrap();

        for doc in corpus {
            let exp_split = trained.encode_ordinary(doc);
            let got_split = gems_encode_split(&gems, &re, doc);
            assert_eq!(exp_split, got_split);
            assert_eq!(gems.decode_tokens(&got_split), doc.as_bytes());
            assert_eq!(trained.decode(exp_split.iter().copied()), doc.as_bytes());

            let exp_raw = fast_raw.encode_ordinary(doc);
            let got_raw = gems.encode_via_backtracking(doc.as_bytes());
            assert_eq!(exp_raw, got_raw);
        }
    }

    #[test]
    fn parity_gate_reports_first_mismatch_doc() {
        let docs = vec!["a".to_owned(), "b".to_owned()];
        let exp = vec![vec![1, 2], vec![3, 4]];
        let got = vec![vec![1, 2], vec![3, 9]];
        let msg = check_id_parity(&docs, &exp, &got).expect("should report mismatch");
        assert!(msg.contains("doc 1"), "unexpected msg: {msg}");
    }

    #[test]
    fn json_report_matches_canonical_multi_op_schema() {
        let mut operations = BTreeMap::new();
        operations.insert(
            "encode_raw".to_owned(),
            OperationReport {
                doc_count: 2,
                total_bytes: 100,
                results: vec![
                    ok_row(
                        "fast-bpe-rs",
                        "0.7.0",
                        "raw &str",
                        "note",
                        vec![0.1, 0.2],
                        100,
                        Some(12.0),
                    ),
                    failed_row(
                        "rust-gems-bpe",
                        "0.2.4",
                        "parity_mismatch",
                        "doc 0 differs".to_owned(),
                    ),
                ],
            },
        );
        let report = Report {
            metadata: Metadata {
                timestamp_utc: "2026-12-25T00:00:00+00:00".to_owned(),
                suite: "encode-rust".to_owned(),
                dataset: "synthetic".to_owned(),
                vocab_size: 290,
                runs: 2,
                warmup: 1,
                interleaved: true,
                max_docs: None,
                threads_requested: Some(2),
                rayon_num_threads: Some("2".to_owned()),
                tokenizers_parallelism: None,
                label: None,
                split_pattern: "(?s).+".to_owned(),
                os: "linux-x86_64".to_owned(),
                arch: "x86_64".to_owned(),
                cpu_model: "Test".to_owned(),
                cpu_count: 2,
                ram_gb: Some(8.0),
                python_version: None,
                rust_version: "rustc 1.100.0".to_owned(),
                git_sha: Some("abc".to_owned()),
                run_url: None,
                parity_docs: 2,
            },
            corpus: CorpusInfo {
                doc_count: 2,
                total_bytes: 100,
            },
            operations,
            not_applicable: vec![NotApplicableRow {
                library: "tiktoken".to_owned(),
                status: "not_applicable".to_owned(),
                reason: "Python only".to_owned(),
            }],
        };
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(value["metadata"]["suite"], "encode-rust");
        assert!(value["metadata"]["python_version"].is_null());
        assert_eq!(value["operations"]["encode_raw"]["total_bytes"], 100);
        assert_eq!(
            value["operations"]["encode_raw"]["results"][0]["status"],
            "ok"
        );
        assert_eq!(
            value["operations"]["encode_raw"]["results"][1]["status"],
            "parity_mismatch"
        );
        assert_eq!(value["not_applicable"][0]["library"], "tiktoken");
        let md = render_markdown(&report);
        assert!(md.contains("`fast-bpe-rs`"));
        assert!(md.contains("`[parity_mismatch]` `rust-gems-bpe`"));
    }
}
