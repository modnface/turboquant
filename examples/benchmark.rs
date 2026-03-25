use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use serde::Serialize;
use turboquant::backend::{sum_squared_error, weighted_sum_in_place, ExecutionBackend};
use turboquant::batch::{
    batch_attention_scores_mse_with_backend, batch_dequantize_mse_with_backend,
    batch_estimate_inner_products_with_backend, batch_quantize_mse_with_backend,
    batch_quantize_prod_with_backend, BatchQuantizedMSE, BatchQuantizedProd,
};
#[cfg(feature = "gpu")]
use turboquant::gpu::WgpuMseBatchRunner;
use turboquant::polar::PolarQuant;
#[cfg(feature = "gpu")]
use turboquant::qjl::QJLQuantized;
use turboquant::trace::KvTrace;
use turboquant::turboquant_mse::TurboQuantMSE;
use turboquant::turboquant_prod::{ProdQuantized, TurboQuantProd};
use turboquant::utils::{inner_product, normalize};
use turboquant::TurboQuantError;

#[derive(Parser, Debug)]
#[command(
    about = "Benchmark TurboQuant on synthetic long-context workloads and exported real-model KV traces"
)]
struct Args {
    #[arg(long)]
    quick: bool,
    #[arg(long)]
    json: bool,
    #[arg(long, value_enum, default_value_t = BackendArg::Simd)]
    backend: BackendArg,
    #[arg(long, default_value_t = 4)]
    bits: u8,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    trace: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    max_queries: usize,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    Scalar,
    Simd,
    #[cfg(feature = "gpu")]
    Wgpu,
}

impl BackendArg {
    fn into_execution_backend(self) -> ExecutionBackend {
        match self {
            Self::Scalar => ExecutionBackend::Scalar,
            Self::Simd => ExecutionBackend::Simd,
            #[cfg(feature = "gpu")]
            Self::Wgpu => ExecutionBackend::Wgpu,
        }
    }
}

#[derive(Debug, Clone)]
struct EvalSample {
    keys: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
    queries: Vec<Vec<f64>>,
    query_positions: Vec<usize>,
}

#[derive(Debug, Clone)]
struct EvalWorkload {
    name: String,
    model: Option<String>,
    source: String,
    dim: usize,
    samples: Vec<EvalSample>,
}

#[derive(Debug, Serialize)]
struct BenchmarkRow {
    workload: String,
    source: String,
    model: Option<String>,
    algorithm: String,
    backend: String,
    bits: u8,
    dim: usize,
    samples: usize,
    tokens: usize,
    queries: usize,
    key_mse: Option<f64>,
    logit_rmse: f64,
    output_rmse: f64,
    recall_at_1: f64,
    recall_at_5: f64,
    recall_at_10: f64,
    compressed_bytes: usize,
    uncompressed_bytes: usize,
    compression_ratio: f64,
    quantize_tokens_per_second: f64,
    query_tokens_per_second: f64,
    aggregate_score: f64,
}

#[derive(Debug, Serialize)]
struct BenchmarkReport {
    mode: String,
    backend: String,
    bits: u8,
    rows: Vec<BenchmarkRow>,
}

#[derive(Debug, Clone, Copy)]
enum Algorithm {
    Mse,
    Prod,
    Polar,
}

impl Algorithm {
    fn name(self) -> &'static str {
        match self {
            Self::Mse => "TurboQuantMSE",
            Self::Prod => "TurboQuantProd",
            Self::Polar => "PolarQuant",
        }
    }
}

#[derive(Default)]
struct MetricsAccumulator {
    query_count: usize,
    logit_sq_error_sum: f64,
    logit_count: usize,
    output_sq_error_sum: f64,
    output_count: usize,
    recall_at_1_sum: f64,
    recall_at_5_sum: f64,
    recall_at_10_sum: f64,
}

impl MetricsAccumulator {
    fn observe(
        &mut self,
        exact_scores: &[f64],
        approx_scores: &[f64],
        exact_output: &[f64],
        approx_output: &[f64],
    ) {
        self.query_count += 1;
        self.logit_sq_error_sum += exact_scores
            .iter()
            .zip(approx_scores.iter())
            .map(|(left, right)| {
                let delta = left - right;
                delta * delta
            })
            .sum::<f64>();
        self.logit_count += exact_scores.len();

        self.output_sq_error_sum += exact_output
            .iter()
            .zip(approx_output.iter())
            .map(|(left, right)| {
                let delta = left - right;
                delta * delta
            })
            .sum::<f64>();
        self.output_count += exact_output.len();

        self.recall_at_1_sum += recall_at_k(exact_scores, approx_scores, 1);
        self.recall_at_5_sum += recall_at_k(exact_scores, approx_scores, 5);
        self.recall_at_10_sum += recall_at_k(exact_scores, approx_scores, 10);
    }

    fn logit_rmse(&self) -> f64 {
        if self.logit_count == 0 {
            0.0
        } else {
            (self.logit_sq_error_sum / self.logit_count as f64).sqrt()
        }
    }

    fn output_rmse(&self) -> f64 {
        if self.output_count == 0 {
            0.0
        } else {
            (self.output_sq_error_sum / self.output_count as f64).sqrt()
        }
    }

    fn recall_at_1(&self) -> f64 {
        average(self.recall_at_1_sum, self.query_count)
    }

    fn recall_at_5(&self) -> f64 {
        average(self.recall_at_5_sum, self.query_count)
    }

    fn recall_at_10(&self) -> f64 {
        average(self.recall_at_10_sum, self.query_count)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let backend = args.backend.into_execution_backend();

    let mut workloads = synthetic_workloads(args.quick, args.seed);
    if let Some(path) = &args.trace {
        workloads.push(load_trace_workload(path)?);
    }

    let mut rows = Vec::new();
    for workload in &workloads {
        for algorithm in [Algorithm::Mse, Algorithm::Prod, Algorithm::Polar] {
            rows.push(evaluate_workload(
                workload,
                algorithm,
                backend,
                args.bits,
                args.seed,
                args.max_queries,
            )?);
        }
    }

    let report = BenchmarkReport {
        mode: if args.quick { "quick" } else { "full" }.to_string(),
        backend: backend.name().to_string(),
        bits: args.bits,
        rows,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_report(&report);
    }

    Ok(())
}

fn synthetic_workloads(quick: bool, seed: u64) -> Vec<EvalWorkload> {
    let presets = if quick {
        vec![
            ("gemma-2b-head", 256usize, 128usize, 12usize, 1usize),
            ("mistral-7b-head", 128usize, 192usize, 16usize, 1usize),
        ]
    } else {
        vec![
            ("gemma-2b-head", 256usize, 1024usize, 96usize, 3usize),
            ("mistral-7b-head", 128usize, 2048usize, 128usize, 4usize),
            ("llama-3.1-8b-head", 128usize, 2048usize, 128usize, 4usize),
        ]
    };

    presets
        .into_iter()
        .enumerate()
        .map(
            |(preset_index, (name, dim, tokens, queries, samples))| EvalWorkload {
                name: name.to_string(),
                model: Some(name.to_string()),
                source: "synthetic".to_string(),
                dim,
                samples: (0..samples)
                    .map(|sample_index| {
                        synthetic_sample(
                            dim,
                            tokens,
                            queries,
                            seed + preset_index as u64 * 10_000 + sample_index as u64,
                        )
                    })
                    .collect(),
            },
        )
        .collect()
}

fn synthetic_sample(dim: usize, token_count: usize, query_count: usize, seed: u64) -> EvalSample {
    let keys = random_unit_vectors(dim, token_count, seed);
    let values = random_unit_vectors(dim, token_count, seed + 1);
    let queries = random_unit_vectors(dim, query_count, seed + 2);
    EvalSample {
        keys,
        values,
        queries,
        query_positions: evenly_spaced_positions(token_count, query_count),
    }
}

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

fn evenly_spaced_positions(token_count: usize, query_count: usize) -> Vec<usize> {
    if token_count == 0 || query_count == 0 {
        return Vec::new();
    }
    if query_count == 1 {
        return vec![token_count - 1];
    }

    let step = (token_count - 1) as f64 / (query_count - 1) as f64;
    (0..query_count)
        .map(|index| ((index as f64) * step).round() as usize)
        .collect()
}

fn load_trace_workload(path: &PathBuf) -> turboquant::Result<EvalWorkload> {
    let trace = KvTrace::load(path)?;
    let name = trace
        .metadata
        .benchmark
        .clone()
        .or_else(|| {
            path.file_stem()
                .map(|stem| stem.to_string_lossy().to_string())
        })
        .unwrap_or_else(|| "trace".to_string());
    let source = trace
        .metadata
        .suite
        .clone()
        .unwrap_or_else(|| "trace".to_string());

    let samples = trace
        .samples
        .into_iter()
        .map(|sample| -> turboquant::Result<EvalSample> {
            Ok(EvalSample {
                keys: normalize_rows(sample.keys)?,
                values: normalize_rows(sample.values)?,
                queries: normalize_rows(sample.queries)?,
                query_positions: sample.query_positions,
            })
        })
        .collect::<turboquant::Result<Vec<_>>>()?;

    Ok(EvalWorkload {
        name,
        model: trace.metadata.model,
        source,
        dim: trace.dim,
        samples,
    })
}

fn normalize_rows(rows: Vec<Vec<f64>>) -> turboquant::Result<Vec<Vec<f64>>> {
    rows.into_iter().map(|row| normalize(&row)).collect()
}

fn evaluate_workload(
    workload: &EvalWorkload,
    algorithm: Algorithm,
    backend: ExecutionBackend,
    bits: u8,
    seed: u64,
    max_queries: usize,
) -> turboquant::Result<BenchmarkRow> {
    let dim = workload.dim;
    let value_quantizer = TurboQuantMSE::new(dim, bits, seed.wrapping_add(1000))?;
    let mse_quantizer = TurboQuantMSE::new(dim, bits, seed)?;
    let prod_quantizer = TurboQuantProd::new(dim, bits.max(2), seed)?;
    let polar_quantizer = PolarQuant::new(dim, seed, bits)?;

    #[cfg(feature = "gpu")]
    let mse_runner = if matches!(backend, ExecutionBackend::Wgpu) {
        Some(WgpuMseBatchRunner::new(&mse_quantizer)?)
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    let _mse_runner: Option<()> = None;

    #[cfg(feature = "gpu")]
    let prod_runner = if matches!(backend, ExecutionBackend::Wgpu) {
        Some(WgpuMseBatchRunner::new(prod_quantizer.mse_stage())?)
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    let _prod_runner: Option<()> = None;

    let mut quantize_time = 0.0f64;
    let mut query_time = 0.0f64;
    let mut compressed_bytes = 0usize;
    let mut token_count = 0usize;
    let mut query_count = 0usize;
    let mut key_mse_sum = 0.0f64;
    let mut key_mse_batches = 0usize;
    let mut metrics = MetricsAccumulator::default();

    for sample in &workload.samples {
        token_count += sample.keys.len();

        let value_start = Instant::now();
        let value_batch =
            batch_quantize_mse_with_backend(backend, &value_quantizer, &sample.values)?;
        let value_quantize_ms = value_start.elapsed().as_secs_f64();
        let reconstructed_values =
            batch_dequantize_mse_with_backend(backend, &value_quantizer, &value_batch)?;

        let key_start = Instant::now();
        let prepared = match algorithm {
            Algorithm::Mse => {
                let batch = batch_quantize_mse_with_backend(backend, &mse_quantizer, &sample.keys)?;
                let key_quantize_ms = key_start.elapsed().as_secs_f64();
                let reconstructed =
                    batch_dequantize_mse_with_backend(backend, &mse_quantizer, &batch)?;
                quantize_time += value_quantize_ms + key_quantize_ms;
                PreparedKeys::Mse {
                    batch,
                    reconstructed,
                }
            }
            Algorithm::Prod => PreparedKeys::Prod {
                batch: {
                    let batch =
                        batch_quantize_prod_with_backend(backend, &prod_quantizer, &sample.keys)?;
                    quantize_time += value_quantize_ms + key_start.elapsed().as_secs_f64();
                    batch
                },
            },
            Algorithm::Polar => {
                let quantized = sample
                    .keys
                    .iter()
                    .map(|key| polar_quantizer.quantize(key))
                    .collect::<turboquant::Result<Vec<_>>>()?;
                let key_quantize_ms = key_start.elapsed().as_secs_f64();
                let reconstructed = quantized
                    .iter()
                    .map(|item| polar_quantizer.dequantize(item))
                    .collect::<turboquant::Result<Vec<_>>>()?;
                quantize_time += value_quantize_ms + key_quantize_ms;
                PreparedKeys::Polar {
                    quantized,
                    reconstructed,
                }
            }
        };

        compressed_bytes += value_batch.total_bytes() + prepared.key_bytes();

        if let Some(mse) = prepared.key_mse(&sample.keys, dim, &prod_quantizer)? {
            key_mse_sum += mse;
            key_mse_batches += 1;
        }

        let query_limit = max_queries_per_sample(sample.queries.len(), max_queries);
        for query_index in 0..query_limit {
            query_count += 1;
            let position = *sample.query_positions.get(query_index).ok_or_else(|| {
                TurboQuantError::LengthMismatch {
                    context: "benchmark query position count".into(),
                    expected: query_limit,
                    got: sample.query_positions.len(),
                }
            })?;
            if position >= sample.keys.len() {
                return Err(TurboQuantError::TraceFormat(format!(
                    "query position {position} is out of range for sample with {} keys",
                    sample.keys.len()
                )));
            }
            let prefix_len = position + 1;
            let exact_scores =
                attention_scores_exact(&sample.keys[..prefix_len], &sample.queries[query_index]);
            let exact_output =
                attention_output(&exact_scores, &sample.values[..prefix_len], dim, backend);

            let query_start = Instant::now();
            let approx_scores_all = match &prepared {
                PreparedKeys::Mse { batch, .. } => score_mse(
                    backend,
                    &mse_quantizer,
                    batch,
                    &sample.queries[query_index],
                    #[cfg(feature = "gpu")]
                    mse_runner.as_ref(),
                )?,
                PreparedKeys::Prod { batch } => score_prod(
                    backend,
                    &prod_quantizer,
                    batch,
                    &sample.queries[query_index],
                    #[cfg(feature = "gpu")]
                    prod_runner.as_ref(),
                )?,
                PreparedKeys::Polar { reconstructed, .. } => {
                    attention_scores_exact(&reconstructed[..], &sample.queries[query_index])
                }
            };
            let approx_scores = approx_scores_all[..prefix_len].to_vec();
            let approx_output = attention_output(
                &approx_scores,
                &reconstructed_values[..prefix_len],
                dim,
                backend,
            );
            query_time += query_start.elapsed().as_secs_f64();

            metrics.observe(&exact_scores, &approx_scores, &exact_output, &approx_output);
        }
    }

    let uncompressed_bytes = token_count * dim * std::mem::size_of::<f32>() * 2;
    let compression_ratio = if compressed_bytes == 0 {
        0.0
    } else {
        uncompressed_bytes as f64 / compressed_bytes as f64
    };
    let recall_mean =
        (metrics.recall_at_1() + metrics.recall_at_5() + metrics.recall_at_10()) / 3.0;
    let aggregate_score = aggregate_score(
        metrics.logit_rmse(),
        metrics.output_rmse(),
        recall_mean,
        compression_ratio,
    );

    Ok(BenchmarkRow {
        workload: workload.name.clone(),
        source: workload.source.clone(),
        model: workload.model.clone(),
        algorithm: algorithm.name().to_string(),
        backend: backend.name().to_string(),
        bits,
        dim,
        samples: workload.samples.len(),
        tokens: token_count,
        queries: query_count,
        key_mse: if key_mse_batches == 0 {
            None
        } else {
            Some(key_mse_sum / key_mse_batches as f64)
        },
        logit_rmse: metrics.logit_rmse(),
        output_rmse: metrics.output_rmse(),
        recall_at_1: metrics.recall_at_1(),
        recall_at_5: metrics.recall_at_5(),
        recall_at_10: metrics.recall_at_10(),
        compressed_bytes,
        uncompressed_bytes,
        compression_ratio,
        quantize_tokens_per_second: rate(token_count, quantize_time),
        query_tokens_per_second: rate(query_count, query_time),
        aggregate_score,
    })
}

enum PreparedKeys {
    Mse {
        batch: BatchQuantizedMSE,
        reconstructed: Vec<Vec<f64>>,
    },
    Prod {
        batch: BatchQuantizedProd,
    },
    Polar {
        quantized: Vec<turboquant::polar::PolarQuantized>,
        reconstructed: Vec<Vec<f64>>,
    },
}

impl PreparedKeys {
    fn key_bytes(&self) -> usize {
        match self {
            Self::Mse { batch, .. } => batch.total_bytes(),
            Self::Prod { batch } => batch.total_bytes(),
            Self::Polar { quantized, .. } => quantized
                .iter()
                .map(|item| item.bytes().ceil() as usize)
                .sum(),
        }
    }

    fn key_mse(
        &self,
        exact_keys: &[Vec<f64>],
        dim: usize,
        prod_quantizer: &TurboQuantProd,
    ) -> turboquant::Result<Option<f64>> {
        match self {
            Self::Mse { reconstructed, .. } | Self::Polar { reconstructed, .. } => {
                Ok(Some(average_squared_error(exact_keys, reconstructed, dim)))
            }
            Self::Prod { batch } => {
                if batch.len() != exact_keys.len() {
                    return Err(TurboQuantError::LengthMismatch {
                        context: "benchmark Prod key count".into(),
                        expected: batch.len(),
                        got: exact_keys.len(),
                    });
                }

                let mut total = 0.0;
                for (index, exact_key) in exact_keys.iter().take(batch.len()).enumerate() {
                    let quantized = ProdQuantized {
                        mse_indices: batch.unpack_mse_indices(index).ok_or_else(|| {
                            TurboQuantError::Internal(format!(
                                "missing packed MSE row {index} in benchmark batch"
                            ))
                        })?,
                        qjl_signs: batch.unpack_qjl_signs(index).ok_or_else(|| {
                            TurboQuantError::Internal(format!(
                                "missing packed QJL row {index} in benchmark batch"
                            ))
                        })?,
                        residual_norm: batch.residual_norm(index).ok_or_else(|| {
                            TurboQuantError::Internal(format!(
                                "missing residual norm row {index} in benchmark batch"
                            ))
                        })?,
                        bit_width: batch.bit_width,
                        dim: batch.dim,
                    };
                    let reconstructed = prod_quantizer.dequantize(&quantized)?;
                    total +=
                        sum_squared_error(ExecutionBackend::default(), exact_key, &reconstructed)
                            / dim as f64;
                }
                Ok(Some(average(total, batch.len())))
            }
        }
    }
}

fn score_mse(
    backend: ExecutionBackend,
    quantizer: &TurboQuantMSE,
    batch: &BatchQuantizedMSE,
    query: &[f64],
    #[cfg(feature = "gpu")] runner: Option<&WgpuMseBatchRunner>,
) -> turboquant::Result<Vec<f64>> {
    #[cfg(feature = "gpu")]
    if matches!(backend, ExecutionBackend::Wgpu) {
        let runner = runner
            .ok_or_else(|| TurboQuantError::UnsupportedBackend("WGPU runner unavailable".into()))?;
        return runner.attention_scores(quantizer, batch, query);
    }

    batch_attention_scores_mse_with_backend(backend, quantizer, batch, query)
}

fn score_prod(
    backend: ExecutionBackend,
    quantizer: &TurboQuantProd,
    batch: &BatchQuantizedProd,
    query: &[f64],
    #[cfg(feature = "gpu")] runner: Option<&WgpuMseBatchRunner>,
) -> turboquant::Result<Vec<f64>> {
    #[cfg(feature = "gpu")]
    if matches!(backend, ExecutionBackend::Wgpu) {
        let mse_indices = (0..batch.len())
            .map(|index| {
                batch.unpack_mse_indices(index).ok_or_else(|| {
                    TurboQuantError::Internal(format!(
                        "missing packed MSE row {index} in benchmark batch"
                    ))
                })
            })
            .collect::<turboquant::Result<Vec<_>>>()?;
        let runner = runner
            .ok_or_else(|| TurboQuantError::UnsupportedBackend("WGPU runner unavailable".into()))?;
        let mut scores = runner.mse_stage_scores_from_indices(&mse_indices, query)?;

        for (index, score) in scores.iter_mut().enumerate() {
            let correction = quantizer.qjl_stage().estimate_inner_product(
                &QJLQuantized {
                    signs: batch.unpack_qjl_signs(index).ok_or_else(|| {
                        TurboQuantError::Internal(format!(
                            "missing packed QJL row {index} in benchmark batch"
                        ))
                    })?,
                    residual_norm: batch.residual_norm(index).ok_or_else(|| {
                        TurboQuantError::Internal(format!(
                            "missing residual norm row {index} in benchmark batch"
                        ))
                    })?,
                    dim: batch.dim,
                },
                query,
            )?;
            *score += correction;
        }
        return Ok(scores);
    }

    batch_estimate_inner_products_with_backend(backend, quantizer, batch, query)
}

fn attention_scores_exact(keys: &[Vec<f64>], query: &[f64]) -> Vec<f64> {
    keys.iter().map(|key| inner_product(key, query)).collect()
}

fn attention_output(
    scores: &[f64],
    values: &[Vec<f64>],
    dim: usize,
    backend: ExecutionBackend,
) -> Vec<f64> {
    if scores.is_empty() {
        return vec![0.0; dim];
    }

    let temperature = 1.0 / (dim as f64).sqrt();
    let scaled: Vec<f64> = scores.iter().map(|score| score * temperature).collect();
    let max_score = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp_scores: Vec<f64> = scaled
        .iter()
        .map(|score| (score - max_score).exp())
        .collect();
    let sum_exp: f64 = exp_scores.iter().sum();
    let weights: Vec<f64> = exp_scores.iter().map(|score| score / sum_exp).collect();

    let mut output = vec![0.0; dim];
    for (weight, value) in weights.iter().zip(values.iter()) {
        weighted_sum_in_place(backend, &mut output, *weight, value);
    }
    output
}

fn average_squared_error(left: &[Vec<f64>], right: &[Vec<f64>], dim: usize) -> f64 {
    let mut total = 0.0;
    for (lhs, rhs) in left.iter().zip(right.iter()) {
        total += sum_squared_error(ExecutionBackend::default(), lhs, rhs) / dim as f64;
    }
    average(total, left.len())
}

fn recall_at_k(exact: &[f64], approx: &[f64], k: usize) -> f64 {
    let k = k.min(exact.len()).min(approx.len());
    if k == 0 {
        return 0.0;
    }

    let exact_top = top_k_indices(exact, k);
    let approx_top = top_k_indices(approx, k);
    let hits = approx_top
        .iter()
        .filter(|index| exact_top.contains(index))
        .count();
    hits as f64 / k as f64
}

fn top_k_indices(values: &[f64], k: usize) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..values.len()).collect();
    indices.sort_by(|left, right| values[*right].total_cmp(&values[*left]));
    indices.truncate(k);
    indices
}

fn aggregate_score(
    logit_rmse: f64,
    output_rmse: f64,
    recall_mean: f64,
    compression_ratio: f64,
) -> f64 {
    let logit_score = 1.0 / (1.0 + logit_rmse);
    let output_score = 1.0 / (1.0 + output_rmse);
    let memory_score = if compression_ratio <= 0.0 {
        0.0
    } else {
        1.0 - (1.0 / compression_ratio).min(1.0)
    };

    100.0 * (0.35 * recall_mean + 0.25 * logit_score + 0.20 * output_score + 0.20 * memory_score)
}

fn max_queries_per_sample(total: usize, max_queries: usize) -> usize {
    if max_queries == 0 {
        total
    } else {
        total.min(max_queries)
    }
}

fn rate(count: usize, seconds: f64) -> f64 {
    if seconds <= f64::EPSILON {
        0.0
    } else {
        count as f64 / seconds
    }
}

fn average(total: f64, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

fn print_report(report: &BenchmarkReport) {
    println!("==============================================");
    println!(
        " TurboQuant Evaluation ({}, backend={}, {}-bit)",
        report.mode, report.backend, report.bits
    );
    println!(" Inspired by the TurboQuant paper's long-context scoring setup.");
    println!("==============================================\n");
    println!(
        "  {:>18} {:>16} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "workload", "algorithm", "dim", "logit", "output", "R@1", "R@5", "ratio", "score"
    );
    println!(
        "  {:-<18} {:-<16} {:-<6} {:-<8} {:-<8} {:-<8} {:-<8} {:-<8} {:-<8}",
        "", "", "", "", "", "", "", "", ""
    );

    for row in &report.rows {
        println!(
            "  {:>18} {:>16} {:>6} {:>8.4} {:>8.4} {:>8.3} {:>8.3} {:>7.1}x {:>7.1}",
            row.workload,
            row.algorithm,
            row.dim,
            row.logit_rmse,
            row.output_rmse,
            row.recall_at_1,
            row.recall_at_5,
            row.compression_ratio,
            row.aggregate_score
        );
    }

    println!("\n  Additional metrics:");
    for row in &report.rows {
        println!(
            "  {} / {}: R@10={:.3}, quantize={:.0} tok/s, query={:.0} q/s, bytes={} -> {}",
            row.workload,
            row.algorithm,
            row.recall_at_10,
            row.quantize_tokens_per_second,
            row.query_tokens_per_second,
            row.uncompressed_bytes,
            row.compressed_bytes
        );
    }
}
