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

//! Parsing and decoding an FSST data page.

use std::sync::Arc;

use bytes::Bytes;

use super::{
    FSST_OFFSET_ENCODING_DELTA, FSST_OFFSET_ENCODING_PLAIN, FSST_PAGE_HEADER_LEN, FsstTable,
};
use crate::data_type::Int32Type;
use crate::encodings::decoding::{Decoder, DeltaBitPackDecoder};
use crate::errors::{ParquetError, Result};

/// A parsed and validated FSST data page.
///
/// Layout (spec §4): page header, offset array, data section. The symbol
/// table comes from the column chunk's symbol table page.
pub(crate) struct FsstPage {
    pub(crate) table: Arc<FsstTable>,
    /// Cumulative end offsets into `data`, one per value. Validated to be
    /// non-decreasing and to end exactly at `data.len()`.
    pub(crate) end_offsets: Vec<i32>,
    /// Concatenated compressed values.
    pub(crate) data: Bytes,
}

impl FsstPage {
    /// Parse a page holding at most `max_values` values, compressed with `table`.
    pub(crate) fn parse(table: Arc<FsstTable>, data: Bytes, max_values: usize) -> Result<Self> {
        let header = data
            .get(..FSST_PAGE_HEADER_LEN)
            .ok_or_else(|| general_err!("FSST: truncated header"))?;
        let offset_encoding = header[0];
        let num_values = i32::from_le_bytes(header[1..5].try_into().unwrap());
        let offset_array_length = i32::from_le_bytes(header[5..9].try_into().unwrap());
        let num_values = usize::try_from(num_values)
            .map_err(|_| general_err!("FSST: negative num_values {}", num_values))?;
        let offset_array_length = usize::try_from(offset_array_length).map_err(|_| {
            general_err!("FSST: negative offset_array_length {}", offset_array_length)
        })?;
        if num_values > max_values {
            return Err(general_err!(
                "FSST: header claims {} values but page holds at most {}",
                num_values,
                max_values
            ));
        }

        let offsets_start = FSST_PAGE_HEADER_LEN;
        let offsets_end = offsets_start
            .checked_add(offset_array_length)
            .filter(|end| *end <= data.len())
            .ok_or_else(|| general_err!("FSST: truncated offset array"))?;

        let end_offsets = read_end_offsets(
            offset_encoding,
            data.slice(offsets_start..offsets_end),
            num_values,
        )?;

        let data_section_len = data.len() - offsets_end;
        let mut prev = 0i32;
        for &end in &end_offsets {
            if end < prev {
                return Err(general_err!(
                    "FSST: offset array is not monotonically non-decreasing"
                ));
            }
            prev = end;
        }
        if prev as usize != data_section_len {
            return Err(general_err!(
                "FSST: last end offset {} does not match data section size {}",
                prev,
                data_section_len
            ));
        }

        Ok(Self {
            table,
            end_offsets,
            data: data.slice(offsets_end..),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.end_offsets.len()
    }

    /// Decompress values `range`, appending them to `out` and the end of each
    /// in `out` to `out_ends`.
    pub(crate) fn decompress_range(
        &self,
        range: std::ops::Range<usize>,
        out: &mut Vec<u8>,
        out_ends: &mut Vec<usize>,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let base = match range.start {
            0 => 0,
            i => self.end_offsets[i - 1] as usize,
        };
        let end = self.end_offsets[range.end - 1] as usize;
        let ends = self.end_offsets[range].iter().map(|&e| e as usize - base);
        self.table
            .decompress_values(&self.data[base..end], ends, out, out_ends)
    }
}

/// Reads the offset array of a page holding `num_values` values (spec §4.4).
fn read_end_offsets(offset_encoding: u8, offsets: Bytes, num_values: usize) -> Result<Vec<i32>> {
    let mut end_offsets = vec![0i32; num_values];
    if num_values == 0 {
        return Ok(end_offsets);
    }
    match offset_encoding {
        FSST_OFFSET_ENCODING_PLAIN => {
            if offsets.len() != num_values * 4 {
                return Err(general_err!(
                    "FSST: plain offset array is {} bytes, expected {}",
                    offsets.len(),
                    num_values * 4
                ));
            }
            let (chunks, _) = offsets.as_chunks::<4>();
            for (dst, chunk) in end_offsets.iter_mut().zip(chunks) {
                *dst = i32::from_le_bytes(*chunk);
            }
        }
        FSST_OFFSET_ENCODING_DELTA => {
            let mut decoder = DeltaBitPackDecoder::<Int32Type>::new();
            decoder.set_data(offsets, num_values)?;
            if decoder.get(&mut end_offsets)? != num_values {
                return Err(general_err!("FSST: truncated offset array"));
            }
        }
        other => return Err(general_err!("FSST: unsupported offset encoding {}", other)),
    }
    Ok(end_offsets)
}
