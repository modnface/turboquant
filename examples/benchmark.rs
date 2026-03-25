//! TurboQuant Benchmark Suite
//!
//! Measures quantization throughput, accuracy, and memory usage across
//! different configurations, dimensions, and bit widths.
//!
//! Run: `cargo run --release --example benchmark`

use std::time::Instant;
use turboquant::kv_cache::{
    KVCacheConfig, MultiHeadConfig, MultiHeadKVCache, QuantStrategy, QuantizedKVCache,
};
use turboquant::polar::PolarQuant;
use turboquant::turboquant_mse::TurboQuantMSE;
use turboquant::turboquant_prod::TurboQuantProd;
use turboquant::utils::{inner_product, normalize};

fn random_unit_vectors(dim: usize, count: usize, seed: u64) -> Vec<Vec<f64>> {
    use rand::SeedableRng;
    use rand_distr::{Distribution, Normal};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    (0..count)
        .map(|_| {
            let raw: Vec<f64> = (0..dim).map(|_| normal.sample(&mut rng)).collect();
            normalize(&raw).unwrap()
        })
        .collect()
}

fn main() {
    println!("========================================");
    println!("  TurboQuant Benchmark Suite");
    println!("========================================\n");

    bench_mse_accuracy();
    bench_prod_accuracy();
    bench_polar_accuracy();
    bench_quantize_throughput();
    bench_kv_cache_incremental();
    bench_multi_head_attention();

    println!("========================================");
    println!("  All benchmarks complete.");
    println!("========================================");
}

/// Benchmark MSE quantizer accuracy across dimensions and bit widths.
fn bench_mse_accuracy() {
    println!("--- TurboQuantMSE: Accuracy vs Bit Width ---\n");
    println!(
        "  {:>6} {:>4}  {:>12} {:>12} {:>10}",
        "dim", "bits", "avg_mse", "bound", "ratio"
    );
    println!(
        "  {:-<6} {:-<4}  {:-<12} {:-<12} {:-<10}",
        "", "", "", "", ""
    );

    for &dim in &[64, 128, 256, 512] {
        let vectors = random_unit_vectors(dim, 100, 42);
        for &bits in &[2u8, 3, 4] {
            let tq = TurboQuantMSE::new(dim, bits, 42).unwrap();
            let mut total_mse = 0.0;
            for v in &vectors {
                total_mse += tq.actual_mse(v).unwrap();
            }
            let avg_mse = total_mse / vectors.len() as f64;
            let bound = tq.distortion_bound();
            let q = tq.quantize(&vectors[0]).unwrap();

            println!(
                "  {:>6} {:>4}  {:>12.8} {:>12.8} {:>9.1}x",
                dim,
                bits,
                avg_mse,
                bound,
                q.compression_ratio()
            );
        }
    }
    println!();
}

/// Benchmark Prod quantizer inner product accuracy.
fn bench_prod_accuracy() {
    println!("--- TurboQuantProd: Inner Product Error ---\n");
    println!(
        "  {:>6} {:>4}  {:>14} {:>14} {:>14}",
        "dim", "bits", "avg_|err|", "max_|err|", "bound"
    );
    println!(
        "  {:-<6} {:-<4}  {:-<14} {:-<14} {:-<14}",
        "", "", "", "", ""
    );

    for &dim in &[64, 128, 256] {
        let vectors = random_unit_vectors(dim, 50, 7);
        let queries = random_unit_vectors(dim, 50, 99);
        for &bits in &[3u8, 4] {
            let tq = TurboQuantProd::new(dim, bits, 7).unwrap();
            let mut total_err = 0.0;
            let mut max_err: f64 = 0.0;

            for (v, q) in vectors.iter().zip(queries.iter()) {
                let true_ip = inner_product(v, q);
                let quant = tq.quantize(v).unwrap();
                let est_ip = tq.estimate_inner_product(&quant, q).unwrap();
                let err = (true_ip - est_ip).abs();
                total_err += err;
                max_err = max_err.max(err);
            }
            let avg_err = total_err / vectors.len() as f64;
            let bound = tq.distortion_bound(1.0);

            println!(
                "  {:>6} {:>4}  {:>14.8} {:>14.8} {:>14.8}",
                dim, bits, avg_err, max_err, bound
            );
        }
    }
    println!();
}

/// Benchmark PolarQuant accuracy.
fn bench_polar_accuracy() {
    println!("--- PolarQuant: Reconstruction Accuracy ---\n");
    println!(
        "  {:>6} {:>4}  {:>12} {:>10}",
        "dim", "bits", "avg_mse", "ratio"
    );
    println!("  {:-<6} {:-<4}  {:-<12} {:-<10}", "", "", "", "");

    for &dim in &[8, 16, 32, 64, 128] {
        let vectors = random_unit_vectors(dim, 50, 42);
        for &bits in &[4u8, 8] {
            let pq = PolarQuant::new(dim, 42, bits).unwrap();
            let mut total_mse = 0.0;

            for v in &vectors {
                let q = pq.quantize(v).unwrap();
                let recon = pq.dequantize(&q).unwrap();
                let mse: f64 = v
                    .iter()
                    .zip(recon.iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    / dim as f64;
                total_mse += mse;
            }
            let avg_mse = total_mse / vectors.len() as f64;
            let q = pq.quantize(&vectors[0]).unwrap();

            println!(
                "  {:>6} {:>4}  {:>12.8} {:>9.1}x",
                dim,
                bits,
                avg_mse,
                q.compression_ratio()
            );
        }
    }
    println!();
}

/// Benchmark quantization throughput (vectors/sec).
fn bench_quantize_throughput() {
    println!("--- Quantization Throughput ---\n");
    println!(
        "  {:>20} {:>6} {:>4}  {:>10} {:>12}",
        "method", "dim", "bits", "count", "vectors/s"
    );
    println!(
        "  {:-<20} {:-<6} {:-<4}  {:-<10} {:-<12}",
        "", "", "", "", ""
    );

    let dim = 128;
    let n = 200;
    let vectors = random_unit_vectors(dim, n, 42);

    // TurboQuantMSE
    for &bits in &[2u8, 4] {
        let tq = TurboQuantMSE::new(dim, bits, 42).unwrap();
        let start = Instant::now();
        for v in &vectors {
            let _ = tq.quantize(v).unwrap();
        }
        let elapsed = start.elapsed();
        let rate = n as f64 / elapsed.as_secs_f64();
        println!(
            "  {:>20} {:>6} {:>4}  {:>10} {:>12.0}",
            "TurboQuantMSE", dim, bits, n, rate
        );
    }

    // TurboQuantProd
    for &bits in &[3u8, 4] {
        let tq = TurboQuantProd::new(dim, bits, 42).unwrap();
        let start = Instant::now();
        for v in &vectors {
            let _ = tq.quantize(v).unwrap();
        }
        let elapsed = start.elapsed();
        let rate = n as f64 / elapsed.as_secs_f64();
        println!(
            "  {:>20} {:>6} {:>4}  {:>10} {:>12.0}",
            "TurboQuantProd", dim, bits, n, rate
        );
    }

    // PolarQuant
    for &bits in &[4u8, 8] {
        let pq = PolarQuant::new(dim, 42, bits).unwrap();
        let start = Instant::now();
        for v in &vectors {
            let _ = pq.quantize(v).unwrap();
        }
        let elapsed = start.elapsed();
        let rate = n as f64 / elapsed.as_secs_f64();
        println!(
            "  {:>20} {:>6} {:>4}  {:>10} {:>12.0}",
            "PolarQuant", dim, bits, n, rate
        );
    }
    println!();
}

/// Benchmark KV cache incremental append performance.
fn bench_kv_cache_incremental() {
    println!("--- KV Cache: Incremental Append Performance ---\n");

    let dim = 128;
    let batch_size = 16;
    let num_batches = 20;

    let config = KVCacheConfig::new(dim)
        .with_key_bits(4)
        .with_value_bits(4)
        .with_key_strategy(QuantStrategy::MSE)
        .with_seed(42);

    let mut cache = QuantizedKVCache::new(config).unwrap();

    println!(
        "  Appending {} batches of {} vectors (dim={})...",
        num_batches, batch_size, dim
    );
    let start = Instant::now();

    for b in 0..num_batches {
        let keys = random_unit_vectors(dim, batch_size, b as u64 * 100);
        let vals = random_unit_vectors(dim, batch_size, b as u64 * 100 + 50);
        cache.append(&keys, &vals).unwrap();
    }
    let elapsed = start.elapsed();

    let stats = cache.stats();
    let total_tokens = num_batches * batch_size;
    println!(
        "  Total tokens: {}, Time: {:.1}ms ({:.0} tokens/s)",
        total_tokens,
        elapsed.as_secs_f64() * 1000.0,
        total_tokens as f64 / elapsed.as_secs_f64()
    );
    println!(
        "  Storage: {} bytes ({:.1}x compression)",
        stats.total_bytes, stats.compression_ratio
    );

    // Benchmark query speed
    let query = &random_unit_vectors(dim, 1, 999)[0];
    let start = Instant::now();
    let n_queries = 100;
    for _ in 0..n_queries {
        let _ = cache.attention_scores(query).unwrap();
    }
    let elapsed = start.elapsed();
    println!(
        "  Attention query ({} tokens): {:.2}ms avg ({} queries)",
        total_tokens,
        elapsed.as_secs_f64() * 1000.0 / n_queries as f64,
        n_queries
    );
    println!();
}

/// Benchmark multi-head attention.
fn bench_multi_head_attention() {
    println!("--- Multi-Head KV Cache ---\n");

    let num_heads = 8;
    let head_dim = 64;
    let seq_len = 32;

    let config = MultiHeadConfig::new(
        num_heads,
        KVCacheConfig::new(head_dim)
            .with_key_bits(4)
            .with_value_bits(4)
            .with_key_strategy(QuantStrategy::Prod)
            .with_seed(42),
    );

    let mut cache = MultiHeadKVCache::new(config).unwrap();

    // Populate with seq_len tokens
    let keys: Vec<Vec<Vec<f64>>> = (0..num_heads)
        .map(|h| random_unit_vectors(head_dim, seq_len, h as u64 * 1000))
        .collect();
    let values: Vec<Vec<Vec<f64>>> = (0..num_heads)
        .map(|h| random_unit_vectors(head_dim, seq_len, h as u64 * 1000 + 500))
        .collect();

    let start = Instant::now();
    cache.append_all(&keys, &values).unwrap();
    let append_time = start.elapsed();

    println!(
        "  Config: {} heads x {} dim, {} tokens, 4-bit Prod",
        num_heads, head_dim, seq_len
    );
    println!("  Append time: {:.1}ms", append_time.as_secs_f64() * 1000.0);

    // Query
    let queries: Vec<Vec<f64>> = (0..num_heads)
        .map(|h| {
            random_unit_vectors(head_dim, 1, 9000 + h as u64)
                .into_iter()
                .next()
                .unwrap()
        })
        .collect();

    let start = Instant::now();
    let outputs = cache.attention_output_all(&queries, 0.0).unwrap();
    let query_time = start.elapsed();

    let concat = cache.concat_outputs(&outputs).unwrap();
    println!(
        "  Attention output time: {:.2}ms",
        query_time.as_secs_f64() * 1000.0
    );
    println!(
        "  Output dim: {} ({}x{})",
        concat.len(),
        num_heads,
        head_dim
    );

    let stats = cache.stats();
    println!(
        "  Memory: {} bytes compressed, {} bytes uncompressed ({:.1}x)",
        stats.total_bytes, stats.uncompressed_bytes, stats.compression_ratio
    );
    println!();
}
