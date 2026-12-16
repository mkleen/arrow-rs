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

//! FSST (Fast Static Symbol Table) string compression, and the FSST encoding
//! of Parquet byte array columns.
//!
//! FSST compresses short strings by replacing frequently occurring substrings
//! (up to 8 bytes) with single-byte codes drawn from a small static symbol
//! table. Because the table is static for a block of values, individual
//! compressed strings can be decompressed independently, which supports
//! random access into the encoded data.
//!
//! A compressed stream is a sequence of 1-byte codes. A code in `0..n_symbols`
//! expands to the symbol with that index; the reserved code `255` (the
//! escape) indicates that the following byte is an uncompressed literal. The
//! symbol table is therefore limited to 255 entries.
//!
//! In a Parquet file, a column chunk holds one symbol table page before its
//! data pages. Each FSST data page holds a header, the end offset of every
//! value, and the compressed values. Section numbers (§) refer to the
//! Parquet FSST specification.
//!
//! The parts, in the order a reviewer may want to read them:
//!
//! * `symbol_table`: training a table with 1-byte codes (the generational
//!   algorithm of the [FSST paper] §4.3), and compressing, decompressing and
//!   serializing with it.
//! * `chunk_encoder`: encoding the data pages of a column chunk, which share
//!   one table, and falling back to PLAIN where FSST does not pay off.
//! * `page`: parsing and decoding an FSST data page.
//! * `symbol_table16`: tables with 2-byte codes (`FSST_16`), which are read
//!   but never written.
//!
//! [FSST paper]: https://www.vldb.org/pvldb/vol13/p2649-boncz.pdf

mod chunk_encoder;
mod page;
mod symbol_table;
mod symbol_table16;

use std::sync::Arc;

use crate::basic::SymbolTableType;
use crate::errors::{ParquetError, Result};

pub(crate) use chunk_encoder::FsstChunkEncoder;
pub(crate) use page::FsstPage;
pub use symbol_table::SymbolTable;
use symbol_table16::SymbolTable16;

/// Escape code: the byte immediately following it is an uncompressed literal.
pub(crate) const FSST_ESCAPE: u8 = 255;

/// Maximum number of symbols in a table. Codes `0..=254` address symbols;
/// code `255` ([`FSST_ESCAPE`]) is reserved for escaped literals.
pub(crate) const FSST_MAX_SYMBOLS: usize = 255;

/// Maximum length, in bytes, of a single symbol.
pub(crate) const FSST_MAX_SYMBOL_LEN: usize = 8;

/// `offset_encoding` value for a plain (little-endian `i32`) offset array
/// (spec §4.4).
pub(crate) const FSST_OFFSET_ENCODING_PLAIN: u8 = 0;

/// `offset_encoding` value for a Delta-Binary-Packed offset array (spec §4.4).
pub(crate) const FSST_OFFSET_ENCODING_DELTA: u8 = 1;

/// Size, in bytes, of the FSST page header (spec §4.4): `offset_encoding` (`u8`)
/// + `num_values` (`i32` LE) + `offset_array_length` (`i32` LE).
const FSST_PAGE_HEADER_LEN: usize = 1 + 4 + 4;

/// The symbol table of a column chunk, read from its symbol table page.
#[derive(Debug, Clone)]
pub(crate) enum FsstTable {
    /// 1-byte codes, [`SymbolTableType::FSST`].
    Fsst(SymbolTable),
    /// 2-byte codes, [`SymbolTableType::FSST_16`].
    Fsst16(SymbolTable16),
}

impl FsstTable {
    /// Parse a symbol table page body (spec §3.3).
    pub(crate) fn parse(data: &[u8], table_type: SymbolTableType) -> Result<Self> {
        match table_type {
            SymbolTableType::FSST => Ok(Self::Fsst(SymbolTable::deserialize(data)?)),
            SymbolTableType::FSST_16 => Ok(Self::Fsst16(SymbolTable16::deserialize(data)?)),
        }
    }

    /// See [`SymbolTable::decompress_values`].
    fn decompress_values(
        &self,
        input: &[u8],
        ends: impl Iterator<Item = usize>,
        out: &mut Vec<u8>,
        out_ends: &mut Vec<usize>,
    ) -> Result<()> {
        match self {
            Self::Fsst(table) => table.decompress_values(input, ends, out, out_ends),
            Self::Fsst16(table) => table.decompress_values(input, ends, out, out_ends),
        }
    }
}

/// The table an [`Encoding::FSST`](crate::basic::Encoding::FSST) data page
/// decodes with, or an error if the column chunk had no symbol table page.
pub(crate) fn fsst_table(table: Option<&Arc<FsstTable>>) -> Result<Arc<FsstTable>> {
    table
        .cloned()
        .ok_or_else(|| general_err!("FSST data page without a symbol table page"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_page_rejects_trailing_bytes() {
        let mut body = vec![1u8, 1, 0, 0, 0, 0, 0, 0, 0, b'a'];
        assert!(FsstTable::parse(&body, SymbolTableType::FSST).is_ok());
        body.push(b'b');
        assert!(FsstTable::parse(&body, SymbolTableType::FSST).is_err());
    }
}
