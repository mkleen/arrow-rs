// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Writes and reads a string or binary column with FSST, PLAIN and
//! PLAIN + ZSTD through the Arrow writer and reader, dictionary encoding off.
//!
//! Inputs:
//! * `urls`: similar URLs, all valid: FSST's well-predicted case.
//! * `mixed_text`: words of random length, some non-ASCII, 10% nulls and
//!   some empty strings: poorly predicted.
//! * `random_chars`: random characters below U+0800, which FSST barely
//!   compresses.
//! * `random_binary`: uniformly random bytes, which FSST cannot compress, so
//!   the writer falls back to PLAIN.
//!
//! Throughput is in raw string bytes.

use std::hint::black_box;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, BinaryArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rand::{RngExt, SeedableRng, rngs::StdRng};

const NUM_ROWS: usize = 256 * 1024;

const WORDS: &[&str] = &[
    "the",
    "of",
    "and",
    "parquet",
    "column",
    "compression",
    "string",
    "Zürich",
    "café",
    "naïve",
    "東京",
    "données",
    "symbol",
    "table",
    "encoding",
    "page",
    "row",
    "group",
];

fn urls() -> StringArray {
    (0..NUM_ROWS)
        .map(|i| {
            Some(format!(
                "https://www.example.com/catalog/{}/item/{i}?ref=search&page={}",
                ["books", "music", "garden", "toys"][i % 4],
                i % 37
            ))
        })
        .collect()
}

fn mixed_text() -> StringArray {
    let mut rng = StdRng::seed_from_u64(42);
    (0..NUM_ROWS)
        .map(|_| match rng.random_range(0..20) {
            0 | 1 => None,
            2 => Some(String::new()),
            _ => {
                let words = rng.random_range(1..12);
                let text: Vec<&str> = (0..words)
                    .map(|_| WORDS[rng.random_range(0..WORDS.len())])
                    .collect();
                Some(text.join(" "))
            }
        })
        .collect()
}

fn random_chars() -> StringArray {
    let mut rng = StdRng::seed_from_u64(7);
    (0..NUM_ROWS)
        .map(|_| {
            // Random characters below U+0800, so every value is valid UTF-8
            // with 1- and 2-byte sequences.
            let len = rng.random_range(0..48);
            let text: String = (0..len)
                .map(|_| char::from_u32(rng.random_range(0x20..0x800)).unwrap_or('?'))
                .collect();
            Some(text)
        })
        .collect()
}

fn random_binary() -> BinaryArray {
    let mut rng = StdRng::seed_from_u64(7);
    (0..NUM_ROWS)
        .map(|_| {
            let len = rng.random_range(0..48);
            Some((0..len).map(|_| rng.random::<u8>()).collect::<Vec<u8>>())
        })
        .collect()
}

struct Config {
    name: &'static str,
    encoding: Encoding,
    compression: Compression,
}

fn configs() -> [Config; 3] {
    [
        Config {
            name: "plain",
            encoding: Encoding::PLAIN,
            compression: Compression::UNCOMPRESSED,
        },
        Config {
            name: "plain_zstd",
            encoding: Encoding::PLAIN,
            compression: Compression::ZSTD(ZstdLevel::default()),
        },
        Config {
            name: "fsst",
            encoding: Encoding::FSST,
            compression: Compression::UNCOMPRESSED,
        },
    ]
}

fn schema(data_type: DataType) -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new("value", data_type, true)]))
}

fn write(batch: &RecordBatch, config: &Config) -> Bytes {
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_encoding(config.encoding)
        .set_compression(config.compression)
        .build();
    let mut buffer = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buffer, batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(buffer)
}

fn read(file: &Bytes, schema: &SchemaRef) -> usize {
    let options = ArrowReaderOptions::new().with_schema(schema.clone());
    ParquetRecordBatchReaderBuilder::try_new_with_options(file.clone(), options)
        .unwrap()
        .build()
        .unwrap()
        .map(|batch| batch.unwrap().num_rows())
        .sum()
}

fn criterion_benchmark(c: &mut Criterion) {
    let strings = [("utf8", DataType::Utf8), ("utf8_view", DataType::Utf8View)];
    let binary = [
        ("binary", DataType::Binary),
        ("binary_view", DataType::BinaryView),
    ];
    let string_input = |array: StringArray| (array.value_data().len(), Arc::new(array) as ArrayRef);
    let inputs = [
        ("urls", string_input(urls()), strings.clone()),
        ("mixed_text", string_input(mixed_text()), strings.clone()),
        ("random_chars", string_input(random_chars()), strings),
        (
            "random_binary",
            {
                let array = random_binary();
                (array.value_data().len(), Arc::new(array) as ArrayRef)
            },
            binary,
        ),
    ];
    for (input, (raw_bytes, array), read_types) in inputs {
        let raw_bytes = raw_bytes as u64;
        let batch = RecordBatch::try_new(schema(array.data_type().clone()), vec![array]).unwrap();

        for config in &configs() {
            let id = format!("{input}/{}", config.name);
            let file = write(&batch, config);
            println!(
                "{id}: {} bytes ({:.2}x of {raw_bytes} raw)",
                file.len(),
                raw_bytes as f64 / file.len() as f64
            );

            let mut group = c.benchmark_group("fsst_strings");
            group.sample_size(10);
            group.throughput(Throughput::Bytes(raw_bytes));
            group.bench_function(format!("write/{id}"), |b| {
                b.iter(|| black_box(write(&batch, config)))
            });
            for (name, data_type) in read_types.clone() {
                let schema = schema(data_type);
                assert_eq!(read(&file, &schema), NUM_ROWS);
                group.bench_function(format!("read_{name}/{id}"), |b| {
                    b.iter(|| black_box(read(&file, &schema)))
                });
            }
            group.finish();
        }
    }
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
