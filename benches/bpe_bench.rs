use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fast_bpe_rs::BPE;
use std::hint::black_box;

fn sample_corpus() -> Vec<String> {
    let base = [
        "The quick brown fox jumps over the lazy dog. Don't stop, it's 2026!",
        "Fast byte-level BPE tokenizer training in Rust with incremental pair buckets.",
        "Overlapping runs: aaa aaaa aaaaa aaaaaa bbb cccc aaab aaaaab.",
        "def encode_batch(docs): return [encode(doc) for doc in docs]",
        "Unicode text: café naïve résumé 東京 日本語 — punctuation != >= <= :: ->",
        "Zero-copy PyArrow string columns feed the parallel Rayon trainer directly.",
    ];
    let mut docs = Vec::with_capacity(base.len() * 64);
    for round in 0..64 {
        for line in base {
            docs.push(format!("{line} sample_{round:03}"));
        }
    }
    docs
}

fn bench_bpe(c: &mut Criterion) {
    let corpus = sample_corpus();
    let total_bytes: u64 = corpus.iter().map(|s| s.len() as u64).sum();

    let mut train_group = c.benchmark_group("train");
    train_group.throughput(Throughput::Bytes(total_bytes));
    train_group.bench_function("default_pattern_vocab_512", |b| {
        b.iter(|| {
            let mut bpe = BPE::default();
            bpe.train(black_box(512), corpus.iter().map(String::as_str));
            black_box(bpe.vocab_size())
        });
    });
    train_group.finish();

    let mut trained = BPE::default();
    trained.train(512, corpus.iter().map(String::as_str));
    let single_doc = corpus[..16].join("\n");
    let batch_docs: Vec<&str> = corpus.iter().take(64).map(String::as_str).collect();
    let batch_bytes: u64 = batch_docs.iter().map(|s| s.len() as u64).sum();
    let encoded_single = trained.encode(&single_doc);

    let mut encode_group = c.benchmark_group("encode");
    encode_group.throughput(Throughput::Bytes(single_doc.len() as u64));
    encode_group.bench_function("single_doc", |b| {
        b.iter(|| black_box(trained.encode(black_box(&single_doc))));
    });
    encode_group.throughput(Throughput::Bytes(batch_bytes));
    encode_group.bench_function("batch_64", |b| {
        b.iter(|| black_box(trained.encode_batch(black_box(&batch_docs))));
    });
    encode_group.finish();

    let mut decode_group = c.benchmark_group("decode");
    decode_group.throughput(Throughput::Bytes(single_doc.len() as u64));
    decode_group.bench_function("single_doc", |b| {
        b.iter(|| black_box(trained.decode(black_box(encoded_single.iter().copied()))));
    });
    decode_group.finish();
}

criterion_group!(benches, bench_bpe);
criterion_main!(benches);
