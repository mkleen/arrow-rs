// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! A symbol table with 1-byte codes: training, compression, decompression and
//! serialization.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

use super::{FSST_ESCAPE, FSST_MAX_SYMBOL_LEN, FSST_MAX_SYMBOLS};
use crate::errors::{ParquetError, Result};

/// Fixed-size header of a serialized symbol-table body (spec §3.3):
/// `symbol_count` (`u8`) + length histogram (`[u8; 8]`).
const FSST_SYMBOL_TABLE_HEADER_LEN: usize = 1 + 8;

/// Number of passes used to grow the symbol table during training.
const TRAINING_GENERATIONS: usize = 5;

/// Number of sample bytes training reads per generation. Training time grows
/// with it; past 64 KiB the gain in compression ratio is below 0.5%.
const TRAINING_SAMPLE_BUDGET: usize = 64 << 10;

/// Number of distinct training codes: 256 byte literals + up to 255 symbols.
const TRAINING_CODES: usize = 256 + FSST_MAX_SYMBOLS;

/// Load up to 8 bytes of `input` as a little-endian `u64`, zero-padded.
#[inline]
fn load_word(input: &[u8]) -> u64 {
    match input.first_chunk::<8>() {
        Some(chunk) => u64::from_le_bytes(*chunk),
        None => {
            let mut buf = [0u8; 8];
            buf[..input.len()].copy_from_slice(input);
            u64::from_le_bytes(buf)
        }
    }
}

/// Picks about `budget` bytes of non-empty values at random, so that the
/// sample sees every part of a page and no periodic pattern in it. A value
/// longer than the remaining budget is cut short. The choice is seeded, so
/// the same values always train the same table.
fn training_sample<'a>(values: impl IntoIterator<Item = &'a [u8]>, budget: usize) -> Vec<&'a [u8]> {
    let values: Vec<&[u8]> = values.into_iter().filter(|v| !v.is_empty()).collect();
    let total: usize = values.iter().map(|v| v.len()).sum();
    if total <= budget {
        return values;
    }
    let mut state = 0x4653_5354_u64;
    let mut sample = Vec::new();
    let mut taken = 0;
    while taken < budget {
        // splitmix64
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut r = state;
        r = (r ^ (r >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        r = (r ^ (r >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        r ^= r >> 31;
        let value = values[((r as u128 * values.len() as u128) >> 64) as usize];
        let value = &value[..value.len().min(budget - taken)];
        taken += value.len();
        sample.push(value);
    }
    sample
}

/// A compression candidate: matches when `input` starts with the `len` bytes
/// packed in `word`.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    word: u64,
    mask: u64,
    len: u8,
    code: u8,
}

/// Multiplicative hasher for the integer keys of symbol selection, which
/// SipHash makes the bottleneck of training.
#[derive(Default)]
struct WordHasher(u64);

impl Hasher for WordHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
}

/// Compression lookup entry for one 2-byte input prefix.
#[derive(Debug, Clone, Copy, Default)]
struct Prefix2 {
    /// Code and length of the longest symbol of at most 2 bytes matching the
    /// prefix; `len == 0` means none (escape).
    code: u8,
    len: u8,
    /// Range in `SymbolTable::long` of the 3+ byte symbols with this prefix.
    start: u8,
    count: u8,
}

/// Compression lookup structures, built on first use so that tables read from
/// pages, which only decode, do not pay for them.
#[derive(Debug, Clone)]
struct CompressIndex {
    /// Symbols of 3+ bytes, grouped by their first two bytes, longest first.
    /// Symbols are distinct, so the first match in a group is the longest.
    long: Vec<Candidate>,
    /// Indexed by the next two input bytes (little-endian): the best match of
    /// at most 2 bytes, and the group in `long` with that prefix. See
    /// [`Prefix2`].
    prefix2: Vec<Prefix2>,
    /// `single[b]`: the code of the 1-byte symbol `b`, if any.
    single: [Option<u8>; 256],
}

impl CompressIndex {
    fn new(symbols: &[Vec<u8>]) -> Self {
        let mut single = [None; 256];
        let mut pairs = Vec::new();
        let mut long = Vec::new();
        for (idx, symbol) in symbols.iter().enumerate() {
            let len = symbol.len();
            let code = idx as u8;
            match len {
                1 => single[symbol[0] as usize] = Some(code),
                2 => pairs.push((u16::from_le_bytes([symbol[0], symbol[1]]), code)),
                _ => long.push(Candidate {
                    word: load_word(symbol),
                    mask: if len == 8 {
                        u64::MAX
                    } else {
                        (1u64 << (len * 8)) - 1
                    },
                    len: len as u8,
                    code,
                }),
            }
        }

        let mut prefix2 = vec![Prefix2::default(); 1 << 16];
        for (first, code) in single.iter().enumerate() {
            if let Some(code) = *code {
                for second in 0..256 {
                    prefix2[first | (second << 8)] = Prefix2 {
                        code,
                        len: 1,
                        ..Prefix2::default()
                    };
                }
            }
        }
        for (prefix, code) in pairs {
            prefix2[prefix as usize].code = code;
            prefix2[prefix as usize].len = 2;
        }
        long.sort_by_key(|c| (c.word as u16, std::cmp::Reverse(c.len)));
        for (start, candidate) in long.iter().enumerate() {
            let entry = &mut prefix2[candidate.word as u16 as usize];
            if entry.count == 0 {
                // At most 255 symbols, so `start` and `count` fit in a u8.
                entry.start = start as u8;
            }
            entry.count += 1;
        }
        Self {
            long,
            prefix2,
            single,
        }
    }

    /// Find the longest symbol that is a prefix of non-empty `input`, returning
    /// its training code (`< 256` for a single-byte literal, `256 + index` for
    /// a table symbol) and the number of input bytes it consumes.
    #[inline]
    fn longest_code(&self, input: &[u8]) -> (usize, usize) {
        match self.match_word(load_word(input), input.len()) {
            Some((idx, len)) => (256 + idx as usize, len),
            None => (input[0] as usize, 1),
        }
    }

    /// Longest symbol matching `word`, the next `min(avail, 8)` input bytes
    /// packed little-endian (higher bytes zero). `avail` must be at least 1.
    #[inline]
    fn match_word(&self, word: u64, avail: usize) -> Option<(u8, usize)> {
        if avail < 2 {
            return self.single[word as u8 as usize].map(|code| (code, 1));
        }
        let entry = self.prefix2[word as u16 as usize];
        if entry.count > 0 {
            let group = &self.long[entry.start as usize..][..entry.count as usize];
            if let Some(c) = group
                .iter()
                .find(|c| c.len as usize <= avail && word & c.mask == c.word)
            {
                return Some((c.code, c.len as usize));
            }
        }
        (entry.len != 0).then_some((entry.code, entry.len as usize))
    }
}

/// A static symbol table mapping 1-byte codes to byte strings.
#[derive(Debug, Clone)]
pub struct SymbolTable {
    /// `symbols[code]` is the byte string that `code` expands to on decode.
    symbols: Vec<Vec<u8>>,
    /// `words[code]`: the symbol's bytes packed little-endian.
    words: Box<[u64; 256]>,
    /// `lens[code]`: the symbol's length; 0 for codes without a symbol,
    /// including [`FSST_ESCAPE`].
    lens: Box<[u8; 256]>,
    index: OnceLock<Box<CompressIndex>>,
}

impl Default for SymbolTable {
    fn default() -> Self {
        Self::with_symbols(Vec::new())
    }
}

impl SymbolTable {
    /// Build a table from an explicit symbol list. The list must contain at
    /// most [`FSST_MAX_SYMBOLS`] distinct symbols, each 1 to
    /// [`FSST_MAX_SYMBOL_LEN`] bytes long.
    fn with_symbols(symbols: Vec<Vec<u8>>) -> Self {
        debug_assert!(symbols.len() <= FSST_MAX_SYMBOLS);
        let mut words = Box::new([0u64; 256]);
        let mut lens = Box::new([0u8; 256]);
        for (idx, symbol) in symbols.iter().enumerate() {
            debug_assert!((1..=FSST_MAX_SYMBOL_LEN).contains(&symbol.len()));
            words[idx] = load_word(symbol);
            lens[idx] = symbol.len() as u8;
        }
        Self {
            symbols,
            words,
            lens,
            index: OnceLock::new(),
        }
    }

    fn index(&self) -> &CompressIndex {
        self.index
            .get_or_init(|| Box::new(CompressIndex::new(&self.symbols)))
    }

    /// Train a symbol table over a set of sample values.
    ///
    /// Implements the generational algorithm from the [FSST paper] §4.3.
    ///
    /// [FSST paper]: https://www.vldb.org/pvldb/vol13/p2649-boncz.pdf
    pub fn train<'a>(samples: impl IntoIterator<Item = &'a [u8]>) -> Self {
        let lines = training_sample(samples, TRAINING_SAMPLE_BUDGET);
        if lines.is_empty() {
            return Self::default();
        }

        let mut symbols: Vec<Vec<u8>> = Vec::new();
        let mut count1 = vec![0u32; TRAINING_CODES];
        let mut count2 = vec![0u32; TRAINING_CODES * TRAINING_CODES];
        // Indexes of the non-zero cells of `count2`, so selection visits only
        // the pairs that occur instead of the whole matrix.
        let mut pairs: Vec<u32> = Vec::new();
        for _ in 0..TRAINING_GENERATIONS {
            let table = Self::with_symbols(symbols.clone());
            let index = table.index();

            // Count single-symbol and adjacent-symbol-pair occurrences over the
            // sample, compressed with the current table.
            count1.fill(0);
            for line in &lines {
                let mut prev: Option<usize> = None;
                let mut i = 0;
                while i < line.len() {
                    let (code, len) = index.longest_code(&line[i..]);
                    count1[code] += 1;
                    if let Some(prev) = prev {
                        let cell = prev * TRAINING_CODES + code;
                        if count2[cell] == 0 {
                            pairs.push(cell as u32);
                        }
                        count2[cell] += 1;
                    }
                    prev = Some(code);
                    i += len;
                }
            }

            symbols = Self::select_symbols(&symbols, &count1, &mut count2, &mut pairs);
        }

        // The serialized symbol table groups symbols by length, so a code is
        // implicitly its position in length order. Sort here (stably) so the
        // codes used for compression match what `deserialize` reconstructs.
        symbols.sort_by_key(|s| s.len());
        Self::with_symbols(symbols)
    }

    /// Picks the next generation's symbols: the [`FSST_MAX_SYMBOLS`]
    /// candidates with the highest gain.
    ///
    /// Candidates are every symbol seen during counting (gain = frequency ×
    /// length, with an 8× boost for single bytes, per the paper's heuristic)
    /// and every concatenation of an adjacent symbol pair that fits in
    /// [`FSST_MAX_SYMBOL_LEN`] bytes (gain = pair frequency × concatenated
    /// length).
    ///
    /// `count1[code]` and `count2[prev * TRAINING_CODES + code]` are indexed
    /// by training code: a byte literal `0..256` or `256 + symbol_index`.
    /// `pairs` lists the non-zero cells of `count2`; both are left zeroed and
    /// empty for the next generation.
    fn select_symbols(
        current: &[Vec<u8>],
        count1: &[u32],
        count2: &mut [u32],
        pairs: &mut Vec<u32>,
    ) -> Vec<Vec<u8>> {
        // Candidates are keyed by their bytes packed little-endian plus length.
        let code_key = |code: usize| -> (u64, usize) {
            if code < 256 {
                (code as u64, 1)
            } else {
                let symbol = &current[code - 256];
                (load_word(symbol), symbol.len())
            }
        };

        let mut candidates: HashMap<(u64, usize), u64, BuildHasherDefault<WordHasher>> =
            HashMap::with_capacity_and_hasher(4096, Default::default());
        for (prev, &freq) in count1.iter().enumerate() {
            if freq == 0 {
                continue;
            }
            let (a, a_len) = code_key(prev);
            let mut gain = u64::from(freq) * a_len as u64;
            if a_len == 1 {
                gain *= 8;
            }
            *candidates.entry((a, a_len)).or_default() += gain;
        }
        for cell in pairs.drain(..) {
            let cell = cell as usize;
            let freq = std::mem::take(&mut count2[cell]);
            let (a, a_len) = code_key(cell / TRAINING_CODES);
            let (b, b_len) = code_key(cell % TRAINING_CODES);
            let len = a_len + b_len;
            if len <= FSST_MAX_SYMBOL_LEN {
                let gain = u64::from(freq) * len as u64;
                *candidates.entry((a | (b << (8 * a_len)), len)).or_default() += gain;
            }
        }

        let mut ranked: Vec<((u64, usize), u64)> = candidates.into_iter().collect();
        // Highest gain first, then longer, then bytewise (for equal lengths,
        // byte order is the order of the byte-swapped words), so the result
        // does not depend on hash iteration order.
        let order = |(a, a_gain): &((u64, usize), u64), (b, b_gain): &((u64, usize), u64)| {
            b_gain
                .cmp(a_gain)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.0.swap_bytes().cmp(&b.0.swap_bytes()))
        };
        if ranked.len() > FSST_MAX_SYMBOLS {
            ranked.select_nth_unstable_by(FSST_MAX_SYMBOLS, order);
            ranked.truncate(FSST_MAX_SYMBOLS);
        }
        ranked.sort_unstable_by(order);
        ranked
            .iter()
            .map(|&((word, len), _)| word.to_le_bytes()[..len].to_vec())
            .collect()
    }

    /// Compress `input`, appending the encoded bytes to `out`.
    pub fn compress(&self, input: &[u8], out: &mut Vec<u8>) {
        let index = self.index();
        out.reserve(input.len() * 2);
        let mut emit = |word: u64, avail: usize| match index.match_word(word, avail) {
            Some((code, len)) => {
                out.push(code);
                len
            }
            None => {
                out.extend_from_slice(&[FSST_ESCAPE, word as u8]);
                1
            }
        };

        let mut i = 0;
        while let Some(chunk) = input.get(i..).and_then(|rest| rest.first_chunk::<8>()) {
            i += emit(u64::from_le_bytes(*chunk), 8);
        }
        // Fewer than 8 bytes left: build their word once and shift it along.
        let tail = &input[i.min(input.len())..];
        let mut word = tail
            .iter()
            .rev()
            .fold(0u64, |word, &b| (word << 8) | u64::from(b));
        let mut j = 0;
        while j < tail.len() {
            let len = emit(word, tail.len() - j);
            word = word.checked_shr(8 * len as u32).unwrap_or(0);
            j += len;
        }
    }

    /// Decompress `input`, appending the decoded bytes to `out`.
    #[cfg(any(test, feature = "experimental"))]
    pub fn decompress(&self, input: &[u8], out: &mut Vec<u8>) -> Result<()> {
        out.reserve(input.len() * FSST_MAX_SYMBOL_LEN);
        self.decompress_reserved(input, out)
    }

    /// Decompress the values of `input` that end at each of `ends`, appending
    /// them to `out` and the end of each in `out` to `out_ends`.
    ///
    /// Faster than [`Self::decompress`] per value, which pays its setup for
    /// every value.
    pub(super) fn decompress_values(
        &self,
        input: &[u8],
        ends: impl Iterator<Item = usize>,
        out: &mut Vec<u8>,
        out_ends: &mut Vec<usize>,
    ) -> Result<()> {
        out.reserve(input.len() * FSST_MAX_SYMBOL_LEN);
        let mut start = 0;
        for end in ends {
            self.decompress_reserved(&input[start..end], out)?;
            out_ends.push(out.len());
            start = end;
        }
        Ok(())
    }

    /// [`Self::decompress`] with `out` already holding capacity for
    /// `input.len() * FSST_MAX_SYMBOL_LEN` more bytes.
    #[inline(always)]
    fn decompress_reserved(&self, input: &[u8], out: &mut Vec<u8>) -> Result<()> {
        let start = out.len();
        let mut invalid = false;
        // A fixed 8-byte copy then truncate compiles to one store, unlike a
        // variable-length copy.
        let mut put = |out: &mut Vec<u8>, code: u8| {
            let len = self.lens[code as usize];
            invalid |= len == 0;
            out.extend_from_slice(&self.words[code as usize].to_le_bytes());
            out.truncate(out.len() - FSST_MAX_SYMBOL_LEN + len as usize);
        };
        let mut i = 0;
        while i < input.len() {
            if let Some(block) = input.get(i..).and_then(|rest| rest.first_chunk::<4>()) {
                // Escape bytes (0xFF) become zero bytes in `inverted`.
                let inverted = !u32::from_le_bytes(*block);
                if inverted.wrapping_sub(0x0101_0101) & !inverted & 0x8080_8080 == 0 {
                    for &code in block {
                        put(out, code);
                    }
                    i += 4;
                    continue;
                }
            }
            let code = input[i];
            if code == FSST_ESCAPE {
                let literal = *input
                    .get(i + 1)
                    .ok_or_else(|| general_err!("FSST: dangling escape at end of stream"))?;
                out.push(literal);
                i += 2;
            } else {
                put(out, code);
                i += 1;
            }
        }
        if invalid {
            out.truncate(start);
            return Err(general_err!("FSST: code not in symbol table"));
        }
        Ok(())
    }

    /// Number of bytes [`serialize`](Self::serialize) will append, so callers
    /// can pre-size their output buffer and record the symbol-table size.
    pub fn serialized_size(&self) -> usize {
        FSST_SYMBOL_TABLE_HEADER_LEN + self.symbols.iter().map(|s| s.len()).sum::<usize>()
    }

    /// Serialize the table as a symbol-table body (spec §3.3):
    ///
    /// 1. `symbol_count` (`u8`),
    /// 2. length histogram (`[u8; 8]`; `histogram[len - 1]` is the number of
    ///    symbols of that length), then
    /// 3. the symbol bytes, concatenated in code order (codes are assigned in
    ///    ascending length order).
    ///
    /// Relies on `self.symbols` being sorted by length (see [`train`](Self::train)).
    pub fn serialize(&self, out: &mut Vec<u8>) {
        debug_assert!(self.symbols.len() <= FSST_MAX_SYMBOLS);
        out.push(self.symbols.len() as u8);

        let mut histogram = [0u8; 8];
        for symbol in &self.symbols {
            debug_assert!((1..=FSST_MAX_SYMBOL_LEN).contains(&symbol.len()));
            histogram[symbol.len() - 1] += 1;
        }
        out.extend_from_slice(&histogram);

        for symbol in &self.symbols {
            out.extend_from_slice(symbol);
        }
    }

    /// Deserialize a symbol-table body written by [`serialize`](Self::serialize),
    /// which must be consumed in full.
    ///
    /// Enforces the spec §3.4/§3.7 invariants: the histogram must sum to
    /// `symbol_count` and the symbol data must be present in full.
    pub(crate) fn deserialize(data: &[u8]) -> Result<Self> {
        let header = data
            .get(..FSST_SYMBOL_TABLE_HEADER_LEN)
            .ok_or_else(|| general_err!("FSST: truncated symbol-table header"))?;
        let symbol_count = header[0] as usize;
        let histogram = &header[1..9];

        let histogram_sum: usize = histogram.iter().map(|&count| count as usize).sum();
        if histogram_sum != symbol_count {
            return Err(general_err!(
                "FSST: corrupt symbol table: length histogram sums to {}, expected symbol_count {}",
                histogram_sum,
                symbol_count
            ));
        }

        let mut symbols = Vec::with_capacity(symbol_count);
        let mut i = FSST_SYMBOL_TABLE_HEADER_LEN;
        for (idx, &count) in histogram.iter().enumerate() {
            let len = idx + 1;
            for _ in 0..count {
                let end = i + len;
                let symbol = data
                    .get(i..end)
                    .ok_or_else(|| general_err!("FSST: truncated symbol data"))?
                    .to_vec();
                symbols.push(symbol);
                i = end;
            }
        }
        if i != data.len() {
            return Err(general_err!(
                "FSST: symbol table page has {} trailing bytes",
                data.len() - i
            ));
        }
        Ok(Self::with_symbols(symbols))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_sample_is_random_and_bounded() {
        let values: Vec<Vec<u8>> = (0..1000u32).map(|i| i.to_le_bytes().to_vec()).collect();
        let refs = || values.iter().map(|v| v.as_slice());
        assert_eq!(training_sample(refs(), 4000).len(), 1000);

        let sample = training_sample(refs(), 400);
        assert_eq!(sample.iter().map(|v| v.len()).sum::<usize>(), 400);
        assert_eq!(sample, training_sample(refs(), 400));
        // A period-4 pattern in the values must not survive in the sample.
        let residues: std::collections::HashSet<u8> = sample.iter().map(|v| v[0] % 4).collect();
        assert_eq!(residues.len(), 4);

        // A value longer than the budget is cut to it; empty values are skipped.
        let long = vec![7u8; 100];
        let sample = training_sample([&[][..], &long, &long], 30);
        assert_eq!(sample, vec![&long[..30]]);
    }

    fn roundtrip(table: &SymbolTable, input: &[u8]) -> Vec<u8> {
        let mut compressed = Vec::new();
        table.compress(input, &mut compressed);
        let mut decompressed = Vec::new();
        table.decompress(&compressed, &mut decompressed).unwrap();
        assert_eq!(decompressed, input, "roundtrip mismatch");
        compressed
    }

    #[test]
    fn empty_table_roundtrips_everything() {
        let table = SymbolTable::train(std::iter::empty());
        let inputs: &[&[u8]] = &[b"", b"hello", b"parquet", &[0u8, 255, 1, 254]];
        for input in inputs {
            roundtrip(&table, input);
        }
    }

    #[test]
    fn trained_table_compresses_repetitive_data() {
        let corpus: Vec<&[u8]> = (0..256)
            .map(|_| b"http://example.com/".as_slice())
            .collect();
        let table = SymbolTable::train(corpus.iter().copied());

        let input = b"http://example.com/path";
        let compressed = roundtrip(&table, input);
        assert!(
            compressed.len() < input.len(),
            "expected compression, got {} >= {}",
            compressed.len(),
            input.len()
        );
    }

    #[test]
    fn trained_table_roundtrips_unseen_bytes() {
        // Bytes never seen in training must still round-trip via escapes.
        let table = SymbolTable::train([b"aaaaaaaa".as_slice(), b"bbbbbbbb".as_slice()]);
        roundtrip(&table, &[0u8, 1, 2, 250, 255]);
        roundtrip(&table, b"aaaabbbb\x00\xff");
    }

    #[test]
    fn serialize_roundtrip_preserves_decoding() {
        let table = SymbolTable::train([b"the quick brown fox".as_slice()]);
        let input = b"the fox";
        let mut compressed = Vec::new();
        table.compress(input, &mut compressed);

        let mut header = Vec::new();
        table.serialize(&mut header);
        let restored = SymbolTable::deserialize(&header).unwrap();

        let mut decompressed = Vec::new();
        restored.decompress(&compressed, &mut decompressed).unwrap();
        assert_eq!(decompressed, input);
    }

    #[test]
    fn serialized_size_matches_serialized_len() {
        let table = SymbolTable::train([b"the quick brown fox".as_slice()]);
        let mut buf = Vec::new();
        table.serialize(&mut buf);
        assert_eq!(buf.len(), table.serialized_size());
    }

    #[test]
    fn decompress_rejects_dangling_escape() {
        let table = SymbolTable::default();
        let mut out = Vec::new();
        assert!(table.decompress(&[FSST_ESCAPE], &mut out).is_err());
    }

    #[test]
    fn decompress_handles_escapes_at_every_position() {
        let table = SymbolTable::with_symbols(vec![b"a".to_vec(), b"bcdefghi".to_vec()]);
        // Escapes at each offset within and across 4-code blocks, mixed with
        // 1- and 8-byte symbols.
        for escape_at in 0..10 {
            let mut input = Vec::new();
            let mut expected = Vec::new();
            for i in 0..10 {
                if i == escape_at {
                    input.extend_from_slice(&[FSST_ESCAPE, b'z']);
                    expected.push(b'z');
                } else if i % 2 == 0 {
                    input.push(0);
                    expected.push(b'a');
                } else {
                    input.push(1);
                    expected.extend_from_slice(b"bcdefghi");
                }
            }
            let mut out = b"prefix".to_vec();
            table.decompress(&input, &mut out).unwrap();
            assert_eq!(&out[..6], b"prefix");
            assert_eq!(&out[6..], expected, "escape at {escape_at}");
        }
    }

    #[test]
    fn decompress_rejects_unknown_code() {
        let table = SymbolTable::with_symbols(vec![b"a".to_vec()]);
        // The unknown code in the 4-code fast path and in the tail.
        for input in [&[0u8, 0, 7, 0][..], &[0, 7]] {
            let mut out = b"prefix".to_vec();
            assert!(table.decompress(input, &mut out).is_err());
            assert_eq!(out, b"prefix");
        }
    }

    #[test]
    fn deserialize_rejects_histogram_sum_mismatch() {
        // symbol_count claims 2 symbols but the histogram sums to 1 (§3.7).
        let mut body = vec![2u8];
        body.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
        body.push(b'a');
        assert!(SymbolTable::deserialize(&body).is_err());
    }

    #[test]
    fn deserialize_rejects_truncated_symbol_data() {
        // Histogram promises one 3-byte symbol but only 2 bytes follow (§3.7).
        let mut body = vec![1u8];
        body.extend_from_slice(&[0, 0, 1, 0, 0, 0, 0, 0]);
        body.extend_from_slice(b"ab");
        assert!(SymbolTable::deserialize(&body).is_err());
    }

    #[test]
    fn deserialize_rejects_truncated_header() {
        assert!(SymbolTable::deserialize(&[0u8; 5]).is_err());
    }
}
