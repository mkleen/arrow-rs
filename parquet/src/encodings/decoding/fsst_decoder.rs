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

use std::marker::PhantomData;
use std::sync::Arc;

use bytes::Bytes;

use crate::basic::{Encoding, Type};
use crate::data_type::DataType;
use crate::data_type::private::ParquetValueType;
use crate::encodings::decoding::Decoder;
use crate::encodings::fsst::{FsstPage, FsstTable, fsst_table};
use crate::errors::{ParquetError, Result};

/// Decoder for the [`FSST`](Encoding::FSST) encoding.
///
/// See [`FsstPage`] for the page layout. Only [`Type::BYTE_ARRAY`] is supported.
pub struct FsstDecoder<T: DataType> {
    table: Option<Arc<FsstTable>>,
    page: Option<FsstPage>,
    /// Index of the next value to produce.
    cursor: usize,
    _phantom: PhantomData<T>,
}

impl<T: DataType> Default for FsstDecoder<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: DataType> FsstDecoder<T> {
    /// Creates a new FSST decoder without a symbol table.
    pub fn new() -> Self {
        Self {
            table: None,
            page: None,
            cursor: 0,
            _phantom: PhantomData,
        }
    }

    /// Creates a new FSST decoder for pages compressed with `table`.
    pub(crate) fn with_table(table: Arc<FsstTable>) -> Self {
        Self {
            table: Some(table),
            ..Self::new()
        }
    }
}

impl<T: DataType> Decoder<T> for FsstDecoder<T> {
    fn set_data(&mut self, data: Bytes, num_values: usize) -> Result<()> {
        if T::get_physical_type() != Type::BYTE_ARRAY {
            return Err(general_err!("FsstDecoder only supports ByteArrayType"));
        }
        self.page = Some(FsstPage::parse(
            fsst_table(self.table.as_ref())?,
            data,
            num_values,
        )?);
        self.cursor = 0;
        Ok(())
    }

    fn get(&mut self, buffer: &mut [T::T]) -> Result<usize> {
        let to_read = buffer.len().min(self.values_left());
        let Some(page) = &self.page else {
            return Ok(0);
        };
        let mut values = Vec::new();
        let mut ends = Vec::with_capacity(to_read);
        page.decompress_range(self.cursor..self.cursor + to_read, &mut values, &mut ends)?;
        // Decoding reserves for the longest possible output; the values share
        // this buffer for as long as any of them lives.
        values.shrink_to_fit();
        let values = Bytes::from(values);
        let mut start = 0;
        for (item, end) in buffer.iter_mut().zip(ends) {
            item.set_from_bytes(values.slice(start..end));
            start = end;
        }
        self.cursor += to_read;
        Ok(to_read)
    }

    fn values_left(&self) -> usize {
        self.page.as_ref().map_or(0, |p| p.len() - self.cursor)
    }

    #[cold]
    fn encoding(&self) -> Encoding {
        Encoding::FSST
    }

    fn skip(&mut self, num_values: usize) -> Result<usize> {
        let to_skip = num_values.min(self.values_left());
        self.cursor += to_skip;
        Ok(to_skip)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bytes::Bytes;

    use crate::basic::{Encoding, SymbolTableType};
    use crate::data_type::{ByteArray, ByteArrayType};
    use crate::encodings::decoding::Decoder;
    use crate::encodings::encoding::Encoder;
    use crate::encodings::encoding::fsst_encoder::FsstEncoder;
    use crate::encodings::fsst::FsstTable;

    use super::FsstDecoder;

    /// A decoder for an empty symbol table (spec §3.3): symbol_count 0 and a
    /// zeroed histogram.
    fn empty_table_decoder() -> FsstDecoder<ByteArrayType> {
        let table = FsstTable::parse(&[0; 9], SymbolTableType::FSST).unwrap();
        FsstDecoder::with_table(Arc::new(table))
    }

    /// Flush `encoder`'s page, returning it and a decoder for its symbol table.
    fn flush(encoder: &mut FsstEncoder<ByteArrayType>) -> (Bytes, FsstDecoder<ByteArrayType>) {
        let page = encoder.flush_buffer().unwrap();
        let table_page = encoder.flush_symbol_table_page(true).unwrap();
        let table = FsstTable::parse(&table_page, SymbolTableType::FSST).unwrap();
        (page, FsstDecoder::with_table(Arc::new(table)))
    }

    /// Build a page body with a plain-encoded offset array and the given data
    /// section.
    fn plain_page(end_offsets: &[i32], data_section: &[u8]) -> Bytes {
        let mut page = vec![0]; // offset_encoding: PLAIN
        page.extend_from_slice(&(end_offsets.len() as i32).to_le_bytes());
        page.extend_from_slice(&((end_offsets.len() * 4) as i32).to_le_bytes());
        for end in end_offsets {
            page.extend_from_slice(&end.to_le_bytes());
        }
        page.extend_from_slice(data_section);
        page.into()
    }

    #[test]
    fn encode_decode_roundtrip() {
        // Repeated so that FSST shrinks the page and does not fall back.
        let values: Vec<ByteArray> = ["hello", "parquet", "", "fsst"]
            .repeat(8)
            .into_iter()
            .map(ByteArray::from)
            .collect();

        let mut encoder = FsstEncoder::<ByteArrayType>::new();
        encoder.put(&values).unwrap();
        assert_eq!(encoder.encoding(), Encoding::FSST);
        let (buffer, mut decoder) = flush(&mut encoder);
        decoder.set_data(buffer, values.len()).unwrap();
        assert_eq!(decoder.values_left(), values.len());

        let mut out = vec![ByteArray::default(); values.len()];
        let read = decoder.get(&mut out).unwrap();
        assert_eq!(read, values.len());
        assert_eq!(out, values);
        assert_eq!(decoder.values_left(), 0);
    }

    #[test]
    fn roundtrip_many_values_exercises_offset_array() {
        let values: Vec<ByteArray> = (0..1000)
            .map(|i| ByteArray::from(format!("https://example.com/item/{i}").as_str()))
            .collect();

        let mut encoder = FsstEncoder::<ByteArrayType>::new();
        encoder.put(&values).unwrap();
        let (buffer, mut decoder) = flush(&mut encoder);
        decoder.set_data(buffer, values.len()).unwrap();

        let mut out = vec![ByteArray::default(); values.len()];
        assert_eq!(decoder.get(&mut out).unwrap(), values.len());
        assert_eq!(out, values);
    }

    #[test]
    fn later_pages_share_the_first_table() {
        let first: Vec<ByteArray> = (0..100)
            .map(|i| ByteArray::from(format!("https://example.com/item/{i}").as_str()))
            .collect();
        // The second value's bytes are not in the table, so they are escaped.
        let second = vec![
            ByteArray::from("https://example.com/other"),
            ByteArray::from(vec![0u8, 0xff]),
        ];

        let mut encoder = FsstEncoder::<ByteArrayType>::new();
        encoder.put(&first).unwrap();
        let (_, mut decoder) = flush(&mut encoder);
        encoder.put(&second).unwrap();
        let page = encoder.flush_buffer().unwrap();
        assert!(encoder.flush_symbol_table_page(true).is_none());

        decoder.set_data(page, second.len()).unwrap();
        let mut out = vec![ByteArray::default(); second.len()];
        assert_eq!(decoder.get(&mut out).unwrap(), second.len());
        assert_eq!(out, second);
    }

    #[test]
    fn rejects_page_without_symbol_table() {
        let page = plain_page(&[2], &[0xFF, b'a']);
        let mut decoder = FsstDecoder::<ByteArrayType>::new();
        assert!(decoder.set_data(page, 1).is_err());
    }

    #[test]
    fn decodes_plain_offset_array() {
        // With an empty symbol table every byte is escaped: "a" -> FF 61,
        // "b" -> FF 62; end offsets [2, 4].
        let page = plain_page(&[2, 4], &[0xFF, b'a', 0xFF, b'b']);

        let mut decoder = empty_table_decoder();
        decoder.set_data(page, 2).unwrap();

        let mut out = vec![ByteArray::default(); 2];
        assert_eq!(decoder.get(&mut out).unwrap(), 2);
        assert_eq!(out, vec![ByteArray::from("a"), ByteArray::from("b")]);
    }

    #[test]
    fn rejects_unknown_offset_encoding() {
        let mut page = vec![99]; // offset_encoding: reserved
        page.extend_from_slice(&1i32.to_le_bytes()); // num_values
        page.extend_from_slice(&4i32.to_le_bytes()); // offset_array_length
        page.extend_from_slice(&0i32.to_le_bytes()); // offset array

        let mut decoder = empty_table_decoder();
        assert!(decoder.set_data(page.into(), 1).is_err());
    }

    #[test]
    fn rejects_non_monotonic_offsets() {
        let page = plain_page(&[4, 2], &[0xFF, b'a', 0xFF, b'b']);
        let mut decoder = empty_table_decoder();
        assert!(decoder.set_data(page, 2).is_err());
    }

    #[test]
    fn rejects_offsets_not_covering_data_section() {
        // Last end offset (2) leaves 2 trailing bytes unaccounted for.
        let page = plain_page(&[2], &[0xFF, b'a', 0xFF, b'b']);
        let mut decoder = empty_table_decoder();
        assert!(decoder.set_data(page, 1).is_err());

        // Last end offset (6) points past the end of the data section.
        let page = plain_page(&[6], &[0xFF, b'a', 0xFF, b'b']);
        let mut decoder = empty_table_decoder();
        assert!(decoder.set_data(page, 1).is_err());
    }

    #[test]
    fn rejects_truncated_header() {
        // offset_encoding only; num_values/offset_array_length missing
        let page = vec![0];
        let mut decoder = empty_table_decoder();
        assert!(decoder.set_data(page.into(), 0).is_err());
    }

    #[test]
    fn skip_values() {
        let values: Vec<ByteArray> = ["a", "bb", "ccc"]
            .repeat(8)
            .into_iter()
            .map(ByteArray::from)
            .collect();

        let mut encoder = FsstEncoder::<ByteArrayType>::new();
        encoder.put(&values).unwrap();
        let (buffer, mut decoder) = flush(&mut encoder);
        decoder.set_data(buffer, values.len()).unwrap();

        assert_eq!(decoder.skip(2).unwrap(), 2);
        let mut out = vec![ByteArray::default(); 1];
        assert_eq!(decoder.get(&mut out).unwrap(), 1);
        assert_eq!(out[0], values[2]);
    }
}
