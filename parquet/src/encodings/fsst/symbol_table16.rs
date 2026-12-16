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

//! A symbol table with 2-byte codes ([`FSST_16`](SymbolTableType::FSST_16)),
//! which this crate decodes but never writes.

#[cfg(doc)]
use crate::basic::SymbolTableType;
use crate::errors::{ParquetError, Result};

/// Maximum symbol length of an [`FSST_16`](SymbolTableType::FSST_16) table.
const FSST16_MAX_SYMBOL_LEN: usize = 16;

/// Maximum number of trained symbols in an
/// [`FSST_16`](SymbolTableType::FSST_16) table, on top of the 256 implicit
/// single-byte symbols.
const FSST16_MAX_TRAINED_SYMBOLS: usize = 65536 - 256;

/// `symbol_count` (`u16`) + length histogram (`[u16; 16]`).
const FSST16_SYMBOL_TABLE_HEADER_LEN: usize = 2 + 2 * 16;

/// A symbol table with 2-byte codes: codes `0..256` are the single bytes,
/// codes from 256 are trained symbols of 2 to 16 bytes. There is no escape.
#[derive(Debug, Clone)]
pub(crate) struct SymbolTable16 {
    /// `words[code]`: the symbol's bytes packed little-endian.
    words: Vec<u128>,
    /// `lens[code]`: the symbol's length.
    lens: Vec<u8>,
}

impl SymbolTable16 {
    /// Parse a symbol table page body (spec §3.3), which must be consumed in
    /// full.
    ///
    /// The spec leaves the 256 single-byte symbols implicit, so
    /// `length_histogram[0]` is 0. Tables that store them explicitly, as
    /// `length_histogram[0] == 256` followed by the bytes `0..=255` in order,
    /// assign the same codes and are accepted too.
    pub(super) fn deserialize(data: &[u8]) -> Result<Self> {
        let header = data
            .get(..FSST16_SYMBOL_TABLE_HEADER_LEN)
            .ok_or_else(|| general_err!("FSST: truncated symbol-table header"))?;
        let symbol_count = u16::from_le_bytes([header[0], header[1]]) as usize;
        let (histogram, _) = header[2..].as_chunks::<2>();
        let histogram: Vec<usize> = histogram
            .iter()
            .map(|c| u16::from_le_bytes(*c) as usize)
            .collect();

        let histogram_sum: usize = histogram.iter().sum();
        if histogram_sum != symbol_count {
            return Err(general_err!(
                "FSST: corrupt symbol table: length histogram sums to {}, expected symbol_count {}",
                histogram_sum,
                symbol_count
            ));
        }
        let explicit_single_bytes = match histogram[0] {
            0 => false,
            256 => true,
            n => {
                return Err(general_err!(
                    "FSST: corrupt FSST_16 symbol table: {} single-byte symbols",
                    n
                ));
            }
        };
        let trained = symbol_count - histogram[0];
        if trained > FSST16_MAX_TRAINED_SYMBOLS {
            return Err(general_err!(
                "FSST: corrupt FSST_16 symbol table: {} symbols",
                symbol_count
            ));
        }
        let data_len: usize = histogram
            .iter()
            .enumerate()
            .map(|(idx, &count)| count * (idx + 1))
            .sum();
        let symbol_data = &data[FSST16_SYMBOL_TABLE_HEADER_LEN..];
        if symbol_data.len() != data_len {
            return Err(general_err!(
                "FSST: symbol data is {} bytes, histogram describes {}",
                symbol_data.len(),
                data_len
            ));
        }
        let (single, mut rest) = symbol_data.split_at(if explicit_single_bytes { 256 } else { 0 });
        if explicit_single_bytes && !single.iter().copied().eq(0..=255u8) {
            return Err(general_err!(
                "FSST: corrupt FSST_16 symbol table: single-byte symbols out of order"
            ));
        }

        let mut words: Vec<u128> = (0..=255u128).collect();
        let mut lens = vec![1u8; 256];
        words.reserve(trained);
        lens.reserve(trained);
        for (idx, &count) in histogram.iter().enumerate().skip(1) {
            let len = idx + 1;
            for _ in 0..count {
                let (symbol, tail) = rest.split_at(len);
                let mut word = [0u8; 16];
                word[..len].copy_from_slice(symbol);
                words.push(u128::from_le_bytes(word));
                lens.push(len as u8);
                rest = tail;
            }
        }
        Ok(Self { words, lens })
    }

    /// See [`SymbolTable::decompress_values`].
    pub(super) fn decompress_values(
        &self,
        input: &[u8],
        ends: impl Iterator<Item = usize>,
        out: &mut Vec<u8>,
        out_ends: &mut Vec<usize>,
    ) -> Result<()> {
        let mut start = 0;
        for end in ends {
            self.decompress(&input[start..end], out)?;
            out_ends.push(out.len());
            start = end;
        }
        Ok(())
    }

    /// Decompress `input`, appending the decoded bytes to `out`.
    fn decompress(&self, input: &[u8], out: &mut Vec<u8>) -> Result<()> {
        let (codes, tail) = input.as_chunks::<2>();
        if !tail.is_empty() {
            return Err(general_err!("FSST: odd-length FSST_16 value"));
        }
        let start = out.len();
        out.reserve(codes.len() * FSST16_MAX_SYMBOL_LEN);
        for code in codes {
            let code = u16::from_le_bytes(*code) as usize;
            let (Some(word), Some(&len)) = (self.words.get(code), self.lens.get(code)) else {
                out.truncate(start);
                return Err(general_err!("FSST: code {} not in symbol table", code));
            };
            // A fixed 16-byte copy then truncate compiles to two stores.
            out.extend_from_slice(&word.to_le_bytes());
            out.truncate(out.len() - FSST16_MAX_SYMBOL_LEN + len as usize);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basic::SymbolTableType;
    use crate::encodings::fsst::FsstTable;

    /// An FSST_16 table page body with the given trained symbols, all of one
    /// length, and optionally the 256 single-byte symbols stored explicitly.
    fn fsst16_body(trained: &[&[u8]], explicit_single_bytes: bool) -> Vec<u8> {
        let single = if explicit_single_bytes { 256 } else { 0 };
        let mut histogram = [0u16; 16];
        histogram[0] = single;
        for symbol in trained {
            histogram[symbol.len() - 1] += 1;
        }
        let count = histogram.iter().sum::<u16>();
        let mut body = count.to_le_bytes().to_vec();
        for n in histogram {
            body.extend_from_slice(&n.to_le_bytes());
        }
        if explicit_single_bytes {
            body.extend(0..=255u8);
        }
        for symbol in trained {
            body.extend_from_slice(symbol);
        }
        body
    }

    fn fsst16_table(body: &[u8]) -> SymbolTable16 {
        match FsstTable::parse(body, SymbolTableType::FSST_16).unwrap() {
            FsstTable::Fsst16(table) => table,
            FsstTable::Fsst(_) => unreachable!(),
        }
    }

    fn fsst16_codes(codes: &[u16]) -> Vec<u8> {
        codes.iter().flat_map(|c| c.to_le_bytes()).collect()
    }

    #[test]
    fn fsst16_decodes_implicit_and_explicit_single_bytes() {
        let trained: &[&[u8]] = &[b"https://", b"example.com/item"];
        // Single bytes, then the 8- and 16-byte trained symbols.
        let input = fsst16_codes(&[b'>' as u16, 256, 257, 0xFF]);
        for explicit in [false, true] {
            let table = fsst16_table(&fsst16_body(trained, explicit));
            let mut out = b"prefix".to_vec();
            table.decompress(&input, &mut out).unwrap();
            assert_eq!(
                out, b"prefix>https://example.com/item\xff",
                "explicit={explicit}"
            );
        }
    }

    #[test]
    fn fsst16_rejects_corrupt_tables() {
        let mut out = Vec::new();
        let table = fsst16_table(&fsst16_body(&[b"ab"], false));
        // Code past the table, and an odd-length value.
        assert!(table.decompress(&fsst16_codes(&[257]), &mut out).is_err());
        assert!(table.decompress(&[0], &mut out).is_err());

        // Single-byte symbols out of order.
        let mut body = fsst16_body(&[], true);
        body.swap(34, 35);
        assert!(FsstTable::parse(&body, SymbolTableType::FSST_16).is_err());
        // Some but not all of the single-byte symbols.
        let body = fsst16_body(&[b"a"], false);
        assert!(FsstTable::parse(&body, SymbolTableType::FSST_16).is_err());
        // Symbol data longer than the histogram describes.
        let mut body = fsst16_body(&[b"ab"], false);
        body.push(b'c');
        assert!(FsstTable::parse(&body, SymbolTableType::FSST_16).is_err());
        // Histogram that does not sum to symbol_count.
        let mut body = fsst16_body(&[b"ab"], false);
        body[0] = 2;
        assert!(FsstTable::parse(&body, SymbolTableType::FSST_16).is_err());
    }
}
