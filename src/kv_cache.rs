use crate::batch::{
    batch_attention_scores_mse, batch_dequantize_mse, batch_estimate_inner_products,
    batch_quantize_mse, batch_quantize_prod, BatchQuantizedMSE, BatchQuantizedProd,
};
use crate::error::{Result, TurboQuantError};
use crate::turboquant_mse::TurboQuantMSE;
use crate::turboquant_prod::TurboQuantProd;

/// Quantization strategy for the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantStrategy {
    /// MSE-optimal quantization (best for reconstruction).
    MSE,
    /// Inner-product-optimal quantization (best for attention scores).
    Prod,
}

/// Configuration for a quantized KV cache.
#[derive(Debug, Clone)]
pub struct KVCacheConfig {
    /// Vector dimension (must match model's head dimension).
    pub dim: usize,
    /// Bits per coordinate for key quantization.
    pub key_bits: u8,
    /// Bits per coordinate for value quantization.
    pub value_bits: u8,
    /// Quantization strategy for keys.
    pub key_strategy: QuantStrategy,
    /// Random seed for quantizer initialization.
    pub seed: u64,
}

impl KVCacheConfig {
    /// Create a default config for a given dimension.
    ///
    /// Defaults: 4-bit keys with Prod strategy, 4-bit values with MSE strategy.
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            key_bits: 4,
            value_bits: 4,
            key_strategy: QuantStrategy::Prod,
            seed: 42,
        }
    }

    /// Set key bit width.
    pub fn with_key_bits(mut self, bits: u8) -> Self {
        self.key_bits = bits;
        self
    }

    /// Set value bit width.
    pub fn with_value_bits(mut self, bits: u8) -> Self {
        self.value_bits = bits;
        self
    }

    /// Set key quantization strategy.
    pub fn with_key_strategy(mut self, strategy: QuantStrategy) -> Self {
        self.key_strategy = strategy;
        self
    }

    /// Set random seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Quantized key storage — either MSE or Prod packed.
#[derive(Debug, Clone)]
#[allow(clippy::upper_case_acronyms)]
enum QuantizedKeys {
    MSE(BatchQuantizedMSE),
    Prod(BatchQuantizedProd),
}

/// A quantized KV cache for a single attention head.
///
/// Manages compressed storage of key and value vectors using TurboQuant,
/// supporting the core operations needed for transformer attention:
///
/// - **Append**: Add new key-value pairs as tokens are generated
/// - **Attention scores**: Compute query-key inner products from compressed keys
/// - **Value retrieval**: Reconstruct value vectors for weighted combination
///
/// Keys can use either MSE or Prod quantization. Values always use MSE
/// (since they need reconstruction, not inner products).
///
/// # Example
///
/// ```rust,no_run
/// use turboquant::kv_cache::{KVCacheConfig, QuantizedKVCache, QuantStrategy};
/// use turboquant::utils::normalize;
///
/// let config = KVCacheConfig::new(64)
///     .with_key_bits(4)
///     .with_value_bits(4)
///     .with_key_strategy(QuantStrategy::Prod);
///
/// let mut cache = QuantizedKVCache::new(config).unwrap();
///
/// // Simulate adding tokens
/// let keys: Vec<Vec<f64>> = vec![normalize(&vec![1.0; 64]).unwrap()];
/// let values: Vec<Vec<f64>> = vec![normalize(&vec![1.0; 64]).unwrap()];
/// cache.append(&keys, &values).unwrap();
/// ```
pub struct QuantizedKVCache {
    /// Configuration.
    config: KVCacheConfig,
    /// Key quantizer (MSE mode).
    key_quantizer_mse: Option<TurboQuantMSE>,
    /// Key quantizer (Prod mode).
    key_quantizer_prod: Option<TurboQuantProd>,
    /// Value quantizer (always MSE).
    value_quantizer: TurboQuantMSE,
    /// Quantized keys.
    keys: Option<QuantizedKeys>,
    /// Quantized values.
    values: Option<BatchQuantizedMSE>,
    /// Number of tokens stored.
    num_tokens: usize,
    /// All raw key vectors (needed for re-quantization on append).
    raw_keys: Vec<Vec<f64>>,
    /// All raw value vectors (needed for re-quantization on append).
    raw_values: Vec<Vec<f64>>,
}

impl QuantizedKVCache {
    /// Create a new quantized KV cache.
    ///
    /// # Arguments
    /// * `config` - Cache configuration (dimension, bit widths, strategy)
    pub fn new(config: KVCacheConfig) -> Result<Self> {
        if config.dim == 0 {
            return Err(TurboQuantError::InvalidDimension(config.dim));
        }

        let value_quantizer = TurboQuantMSE::new(config.dim, config.value_bits, config.seed + 2)?;

        let (key_quantizer_mse, key_quantizer_prod) = match config.key_strategy {
            QuantStrategy::MSE => {
                let kq = TurboQuantMSE::new(config.dim, config.key_bits, config.seed)?;
                (Some(kq), None)
            }
            QuantStrategy::Prod => {
                let kq = TurboQuantProd::new(config.dim, config.key_bits, config.seed)?;
                (None, Some(kq))
            }
        };

        Ok(Self {
            config,
            key_quantizer_mse,
            key_quantizer_prod,
            value_quantizer,
            keys: None,
            values: None,
            num_tokens: 0,
            raw_keys: Vec::new(),
            raw_values: Vec::new(),
        })
    }

    /// Append new key-value pairs to the cache.
    ///
    /// Each call adds `keys.len()` new tokens. Keys and values must have
    /// the same length and matching dimension.
    pub fn append(&mut self, keys: &[Vec<f64>], values: &[Vec<f64>]) -> Result<()> {
        if keys.len() != values.len() {
            return Err(TurboQuantError::DimensionMismatch {
                expected: keys.len(),
                got: values.len(),
            });
        }

        // Accumulate raw vectors
        self.raw_keys.extend_from_slice(keys);
        self.raw_values.extend_from_slice(values);
        self.num_tokens += keys.len();

        // Re-quantize all vectors (batch quantization is fast)
        self.requantize_all()
    }

    /// Re-quantize all accumulated vectors.
    fn requantize_all(&mut self) -> Result<()> {
        // Quantize keys
        match self.config.key_strategy {
            QuantStrategy::MSE => {
                let kq = self.key_quantizer_mse.as_ref().unwrap();
                let batch = batch_quantize_mse(kq, &self.raw_keys)?;
                self.keys = Some(QuantizedKeys::MSE(batch));
            }
            QuantStrategy::Prod => {
                let kq = self.key_quantizer_prod.as_ref().unwrap();
                let batch = batch_quantize_prod(kq, &self.raw_keys)?;
                self.keys = Some(QuantizedKeys::Prod(batch));
            }
        }

        // Quantize values (always MSE)
        let vbatch = batch_quantize_mse(&self.value_quantizer, &self.raw_values)?;
        self.values = Some(vbatch);

        Ok(())
    }

    /// Compute attention scores: inner product of query with each key.
    ///
    /// For `Prod` strategy, uses the two-stage estimator for better accuracy.
    /// For `MSE` strategy, reconstructs keys and computes exact inner products.
    ///
    /// Returns a vector of scores, one per cached token.
    pub fn attention_scores(&self, query: &[f64]) -> Result<Vec<f64>> {
        if query.len() != self.config.dim {
            return Err(TurboQuantError::DimensionMismatch {
                expected: self.config.dim,
                got: query.len(),
            });
        }

        if self.num_tokens == 0 {
            return Ok(Vec::new());
        }

        match &self.keys {
            Some(QuantizedKeys::MSE(batch)) => {
                let kq = self.key_quantizer_mse.as_ref().unwrap();
                batch_attention_scores_mse(kq, batch, query)
            }
            Some(QuantizedKeys::Prod(batch)) => {
                let kq = self.key_quantizer_prod.as_ref().unwrap();
                batch_estimate_inner_products(kq, batch, query)
            }
            None => Ok(Vec::new()),
        }
    }

    /// Reconstruct all value vectors from the cache.
    ///
    /// Returns the dequantized value vectors for weighted combination
    /// in the attention output computation.
    pub fn reconstruct_values(&self) -> Result<Vec<Vec<f64>>> {
        match &self.values {
            Some(batch) => batch_dequantize_mse(&self.value_quantizer, batch),
            None => Ok(Vec::new()),
        }
    }

    /// Compute the full attention output for a query.
    ///
    /// Performs: softmax(Q·K^T / √d) · V
    ///
    /// # Arguments
    /// * `query` - The query vector (unit-norm)
    /// * `temperature` - Scaling factor (typically 1/√d_k, pass 0.0 to auto-compute)
    ///
    /// # Returns
    /// The attention-weighted value vector.
    pub fn attention_output(&self, query: &[f64], temperature: f64) -> Result<Vec<f64>> {
        if self.num_tokens == 0 {
            return Ok(vec![0.0; self.config.dim]);
        }

        let scores = self.attention_scores(query)?;
        let values = self.reconstruct_values()?;

        // Apply temperature scaling
        let temp = if temperature <= 0.0 {
            1.0 / (self.config.dim as f64).sqrt()
        } else {
            temperature
        };

        let scaled: Vec<f64> = scores.iter().map(|&s| s * temp).collect();

        // Softmax
        let max_score = scaled.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exp_scores: Vec<f64> = scaled.iter().map(|&s| (s - max_score).exp()).collect();
        let sum_exp: f64 = exp_scores.iter().sum();

        let weights: Vec<f64> = exp_scores.iter().map(|&e| e / sum_exp).collect();

        // Weighted sum of values
        let mut output = vec![0.0; self.config.dim];
        for (w, v) in weights.iter().zip(values.iter()) {
            for (o, &vi) in output.iter_mut().zip(v.iter()) {
                *o += w * vi;
            }
        }

        Ok(output)
    }

    /// Number of tokens currently in the cache.
    pub fn num_tokens(&self) -> usize {
        self.num_tokens
    }

    /// Vector dimension.
    pub fn dim(&self) -> usize {
        self.config.dim
    }

    /// Get cache memory statistics.
    pub fn stats(&self) -> CacheStats {
        let key_bytes = match &self.keys {
            Some(QuantizedKeys::MSE(b)) => b.total_bytes(),
            Some(QuantizedKeys::Prod(b)) => b.total_bytes(),
            None => 0,
        };
        let value_bytes = self.values.as_ref().map_or(0, |b| b.total_bytes());
        let uncompressed = self.num_tokens * self.config.dim * 4 * 2; // keys + values, f32

        CacheStats {
            num_tokens: self.num_tokens,
            dim: self.config.dim,
            key_bits: self.config.key_bits,
            value_bits: self.config.value_bits,
            key_strategy: self.config.key_strategy,
            key_bytes,
            value_bytes,
            total_bytes: key_bytes + value_bytes,
            uncompressed_bytes: uncompressed,
            compression_ratio: if key_bytes + value_bytes > 0 {
                uncompressed as f64 / (key_bytes + value_bytes) as f64
            } else {
                0.0
            },
        }
    }

    /// Clear the cache, removing all tokens.
    pub fn clear(&mut self) {
        self.keys = None;
        self.values = None;
        self.raw_keys.clear();
        self.raw_values.clear();
        self.num_tokens = 0;
    }
}

/// Statistics about a quantized KV cache.
#[derive(Debug, Clone)]
pub struct CacheStats {
    /// Number of cached tokens.
    pub num_tokens: usize,
    /// Vector dimension.
    pub dim: usize,
    /// Key bit width.
    pub key_bits: u8,
    /// Value bit width.
    pub value_bits: u8,
    /// Key quantization strategy.
    pub key_strategy: QuantStrategy,
    /// Key storage in bytes.
    pub key_bytes: usize,
    /// Value storage in bytes.
    pub value_bytes: usize,
    /// Total storage in bytes.
    pub total_bytes: usize,
    /// Uncompressed size (f32, keys + values).
    pub uncompressed_bytes: usize,
    /// Compression ratio.
    pub compression_ratio: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::{inner_product, normalize};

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

    #[test]
    fn test_kv_cache_basic_mse() {
        let config = KVCacheConfig::new(64)
            .with_key_bits(4)
            .with_value_bits(4)
            .with_key_strategy(QuantStrategy::MSE);

        let mut cache = QuantizedKVCache::new(config).unwrap();
        assert_eq!(cache.num_tokens(), 0);

        let keys = random_unit_vectors(64, 8, 1);
        let values = random_unit_vectors(64, 8, 2);
        cache.append(&keys, &values).unwrap();

        assert_eq!(cache.num_tokens(), 8);

        let query = &random_unit_vectors(64, 1, 3)[0];
        let scores = cache.attention_scores(query).unwrap();
        assert_eq!(scores.len(), 8);

        // Verify scores are close to true inner products
        for (i, &score) in scores.iter().enumerate() {
            let true_ip = inner_product(&keys[i], query);
            assert!(
                (true_ip - score).abs() < 0.2,
                "key {}: true={:.4}, est={:.4}",
                i,
                true_ip,
                score
            );
        }
    }

    #[test]
    fn test_kv_cache_basic_prod() {
        let config = KVCacheConfig::new(64)
            .with_key_bits(3)
            .with_key_strategy(QuantStrategy::Prod);

        let mut cache = QuantizedKVCache::new(config).unwrap();

        let keys = random_unit_vectors(64, 8, 10);
        let values = random_unit_vectors(64, 8, 20);
        cache.append(&keys, &values).unwrap();

        let query = &random_unit_vectors(64, 1, 30)[0];
        let scores = cache.attention_scores(query).unwrap();
        assert_eq!(scores.len(), 8);
    }

    #[test]
    fn test_kv_cache_incremental_append() {
        let config = KVCacheConfig::new(64)
            .with_key_bits(4)
            .with_value_bits(4)
            .with_key_strategy(QuantStrategy::MSE);

        let mut cache = QuantizedKVCache::new(config).unwrap();

        // Append in batches
        let keys1 = random_unit_vectors(64, 4, 1);
        let vals1 = random_unit_vectors(64, 4, 2);
        cache.append(&keys1, &vals1).unwrap();
        assert_eq!(cache.num_tokens(), 4);

        let keys2 = random_unit_vectors(64, 3, 3);
        let vals2 = random_unit_vectors(64, 3, 4);
        cache.append(&keys2, &vals2).unwrap();
        assert_eq!(cache.num_tokens(), 7);
    }

    #[test]
    fn test_kv_cache_attention_output() {
        let config = KVCacheConfig::new(64)
            .with_key_bits(4)
            .with_value_bits(4)
            .with_key_strategy(QuantStrategy::MSE);

        let mut cache = QuantizedKVCache::new(config).unwrap();

        let keys = random_unit_vectors(64, 8, 1);
        let values = random_unit_vectors(64, 8, 2);
        cache.append(&keys, &values).unwrap();

        let query = &random_unit_vectors(64, 1, 3)[0];
        let output = cache.attention_output(query, 0.0).unwrap();
        assert_eq!(output.len(), 64);

        // Output should be a weighted combination of values → finite and bounded
        for &v in &output {
            assert!(v.is_finite(), "output contains non-finite value");
        }
    }

    #[test]
    fn test_kv_cache_stats() {
        let config = KVCacheConfig::new(128)
            .with_key_bits(4)
            .with_value_bits(4)
            .with_key_strategy(QuantStrategy::MSE);

        let mut cache = QuantizedKVCache::new(config).unwrap();

        let keys = random_unit_vectors(128, 16, 1);
        let values = random_unit_vectors(128, 16, 2);
        cache.append(&keys, &values).unwrap();

        let stats = cache.stats();
        assert_eq!(stats.num_tokens, 16);
        assert_eq!(stats.dim, 128);
        assert!(stats.compression_ratio > 1.0);
        assert!(stats.total_bytes > 0);
        assert!(stats.total_bytes < stats.uncompressed_bytes);
    }

    #[test]
    fn test_kv_cache_clear() {
        let config = KVCacheConfig::new(64).with_key_strategy(QuantStrategy::MSE);
        let mut cache = QuantizedKVCache::new(config).unwrap();

        let keys = random_unit_vectors(64, 4, 1);
        let values = random_unit_vectors(64, 4, 2);
        cache.append(&keys, &values).unwrap();
        assert_eq!(cache.num_tokens(), 4);

        cache.clear();
        assert_eq!(cache.num_tokens(), 0);

        let query = &random_unit_vectors(64, 1, 3)[0];
        let scores = cache.attention_scores(query).unwrap();
        assert!(scores.is_empty());
    }

    #[test]
    fn test_kv_cache_empty_attention() {
        let config = KVCacheConfig::new(64).with_key_strategy(QuantStrategy::MSE);
        let cache = QuantizedKVCache::new(config).unwrap();

        let query = &random_unit_vectors(64, 1, 1)[0];
        let scores = cache.attention_scores(query).unwrap();
        assert!(scores.is_empty());

        let output = cache.attention_output(query, 0.0).unwrap();
        assert_eq!(output.len(), 64);
        assert!(output.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_kv_cache_dimension_mismatch() {
        let config = KVCacheConfig::new(64).with_key_strategy(QuantStrategy::MSE);
        let mut cache = QuantizedKVCache::new(config).unwrap();

        let keys = random_unit_vectors(64, 4, 1);
        let values = random_unit_vectors(64, 4, 2);
        cache.append(&keys, &values).unwrap();

        // Wrong dimension query
        let bad_query = vec![0.0; 32];
        assert!(cache.attention_scores(&bad_query).is_err());
    }

    #[test]
    fn test_kv_cache_reconstruct_values() {
        let config = KVCacheConfig::new(64)
            .with_value_bits(4)
            .with_key_strategy(QuantStrategy::MSE);

        let mut cache = QuantizedKVCache::new(config).unwrap();

        let keys = random_unit_vectors(64, 4, 1);
        let values = random_unit_vectors(64, 4, 2);
        cache.append(&keys, &values).unwrap();

        let recon_values = cache.reconstruct_values().unwrap();
        assert_eq!(recon_values.len(), 4);

        // Reconstructed values should be close to originals
        for (orig, recon) in values.iter().zip(recon_values.iter()) {
            let mse: f64 = orig
                .iter()
                .zip(recon.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                / 64.0;
            assert!(mse < 0.1, "Value reconstruction MSE {} too large", mse);
        }
    }
}
