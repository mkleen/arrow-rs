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

//! Encoding the data pages of a column chunk.

use bytes::Bytes;

use super::{FSST_OFFSET_ENCODING_DELTA, FSST_PAGE_HEADER_LEN, SymbolTable};
use crate::basic::Encoding;
#[cfg(doc)]
use crate::basic::SymbolTableType;
use crate::data_type::Int32Type;
use crate::encodings::encoding::{DeltaBitPackEncoder, Encoder};
use crate::errors::{ParquetError, Result};

/// Compress `values` with `table`, returning the data section and each
/// value's end offset.
fn compress(table: &SymbolTable, values: &[&[u8]], raw_len: usize) -> Result<(Vec<u8>, Vec<i32>)> {
    let mut data_section = Vec::with_capacity(raw_len);
    let mut end_offsets = Vec::with_capacity(values.len());
    for value in values {
        table.compress(value, &mut data_section);
        end_offsets.push(end_offset(data_section.len())?);
    }
    Ok((data_section, end_offsets))
}

/// An FSST data page body (spec §4): header, Delta-Binary-Packed end
/// offsets, data section.
fn fsst_page(num_values: i32, end_offsets: &[i32], data_section: &[u8]) -> Result<Vec<u8>> {
    let mut offset_encoder = DeltaBitPackEncoder::<Int32Type>::new();
    offset_encoder.put(end_offsets)?;
    let offset_bytes = offset_encoder.flush_buffer()?;
    let offset_array_length: i32 = offset_bytes
        .len()
        .try_into()
        .map_err(|_| general_err!("FSST: offset array exceeds i32::MAX bytes"))?;

    let mut out =
        Vec::with_capacity(FSST_PAGE_HEADER_LEN + offset_bytes.len() + data_section.len());
    out.push(FSST_OFFSET_ENCODING_DELTA);
    out.extend_from_slice(&num_values.to_le_bytes());
    out.extend_from_slice(&offset_array_length.to_le_bytes());
    out.extend_from_slice(&offset_bytes);
    out.extend_from_slice(data_section);
    Ok(out)
}

/// A PLAIN data page body: each value prefixed with its 4-byte length.
fn encode_plain(values: &[&[u8]], raw_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw_len + values.len() * 4);
    for value in values {
        out.extend_from_slice(&(value.len() as u32).to_le_bytes());
        out.extend_from_slice(value);
    }
    out
}

fn end_offset(len: usize) -> Result<i32> {
    len.try_into()
        .map_err(|_| general_err!("FSST: data section exceeds i32::MAX bytes"))
}

/// Encodes the FSST pages of one column chunk, which share one symbol table
/// (spec §3.1). The table is trained on the first page that holds a
/// non-empty value: pages before it hold no string bytes, so they encode the
/// same under any table.
#[derive(Default)]
pub(crate) struct FsstChunkEncoder {
    state: ChunkState,
    /// The symbol table page, until it is handed to the column writer.
    table_page: Option<Bytes>,
}

enum ChunkState {
    /// No page with string bytes yet. `encoded_empty`: FSST pages without
    /// string bytes were encoded, and need a table that any table can be.
    Untrained {
        encoded_empty: bool,
    },
    Fsst(SymbolTable),
    /// The table trained on the first page with string bytes did not shrink
    /// them, so the chunk is PLAIN from then on.
    Plain,
}

impl Default for ChunkState {
    fn default() -> Self {
        Self::Untrained {
            encoded_empty: false,
        }
    }
}

fn table_page(table: &SymbolTable) -> Bytes {
    let mut out = Vec::with_capacity(table.serialized_size());
    table.serialize(&mut out);
    out.into()
}

impl FsstChunkEncoder {
    /// Encode `values` as the body of one data page, returning it with its
    /// encoding: FSST, or PLAIN once the chunk has fallen back.
    pub(crate) fn encode_page(&mut self, values: &[&[u8]]) -> Result<(Vec<u8>, Encoding)> {
        let num_values: i32 = values
            .len()
            .try_into()
            .map_err(|_| general_err!("FSST can encode at most i32::MAX values"))?;
        let raw_len: usize = values.iter().map(|v| v.len()).sum();

        let (data_section, end_offsets) = match &mut self.state {
            ChunkState::Plain => return Ok((encode_plain(values, raw_len), Encoding::PLAIN)),
            ChunkState::Fsst(table) => compress(table, values, raw_len)?,
            ChunkState::Untrained { encoded_empty } if raw_len == 0 => {
                *encoded_empty = true;
                (Vec::new(), vec![0; values.len()])
            }
            ChunkState::Untrained { encoded_empty } => {
                let encoded_empty = *encoded_empty;
                let table = SymbolTable::train(values.iter().copied());
                let (data_section, end_offsets) = compress(&table, values, raw_len)?;
                // Deciding once per chunk spares later pages the cost of
                // compressing with a table that does not pay off.
                if data_section.len() >= raw_len {
                    if encoded_empty {
                        self.table_page = Some(table_page(&SymbolTable::default()));
                    }
                    self.state = ChunkState::Plain;
                    return Ok((encode_plain(values, raw_len), Encoding::PLAIN));
                }
                self.table_page = Some(table_page(&table));
                self.state = ChunkState::Fsst(table);
                (data_section, end_offsets)
            }
        };
        Ok((
            fsst_page(num_values, &end_offsets, &data_section)?,
            Encoding::FSST,
        ))
    }

    /// An encoder whose table is trained on `values`, so it never falls
    /// back to PLAIN.
    #[cfg(test)]
    pub(crate) fn trained_on(values: &[&[u8]]) -> Self {
        let table = SymbolTable::train(values.iter().copied());
        Self {
            table_page: Some(table_page(&table)),
            state: ChunkState::Fsst(table),
        }
    }

    /// The encoding of the pages [`Self::encode_page`] returns from now on.
    pub(crate) fn encoding(&self) -> Encoding {
        match self.state {
            ChunkState::Plain => Encoding::PLAIN,
            _ => Encoding::FSST,
        }
    }

    /// Whether data pages must still wait for a symbol table page.
    pub(crate) fn awaits_symbol_table(&self) -> bool {
        self.table_page.is_some() || matches!(self.state, ChunkState::Untrained { .. })
    }

    /// The body of the chunk's [`SymbolTableType::FSST`] symbol table page,
    /// once, as soon as the table is known. Every page of the chunk,
    /// including those already encoded, must be written after it.
    ///
    /// With `chunk_end`, a chunk whose pages held no string bytes gets an
    /// empty table, since every FSST page needs one.
    pub(crate) fn take_symbol_table_page(&mut self, chunk_end: bool) -> Option<Bytes> {
        if let ChunkState::Untrained { encoded_empty } = &mut self.state
            && chunk_end
            && std::mem::take(encoded_empty)
        {
            self.table_page = Some(table_page(&SymbolTable::default()));
        }
        self.table_page.take()
    }
}
