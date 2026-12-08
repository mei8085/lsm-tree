//! Regression test for task 985.
//!
//! An LZ4-compressed key-value-separated tree relocates live blobs during
//! major compaction (GC defragmentation). The relocated blob file copies the
//! already-compressed payload bytes verbatim (passthrough), but its persisted
//! metadata must still record `CompressionType::Lz4`. Otherwise, after closing
//! and reopening the tree, the blob reader treats the payload as uncompressed
//! and returns the raw LZ4 bytes instead of the original values.
//!
//! The test also verifies the space and read-latency acceptance bounds from the
//! task: 200 values totaling ~6 MiB, relocated disk usage within 1.05x of the
//! original compressed result, and reading all values after reopen in <= 20 ms
//! in optimized builds.

use lsm_tree::{AbstractTree, KvSeparationOptions, SeqNo, SequenceNumberCounter};
use test_log::test;

#[cfg(feature = "lz4")]
use std::time::{Duration, Instant};

#[cfg(feature = "lz4")]
const VALUE_COUNT: usize = 200;
#[cfg(feature = "lz4")]
const VALUE_LEN: usize = 31_457; // 200 * 31_457 = 6,291,400 bytes (~6 MiB)
#[cfg(feature = "lz4")]
const MAX_READ_TIME: Duration = Duration::from_millis(20);

#[cfg(feature = "lz4")]
fn make_value(index: usize) -> Vec<u8> {
    // Deterministic, structured payload: a repeating per-value unit keeps LZ4
    // effective while still exercising full 31 KiB decode per value.
    let mut value = Vec::with_capacity(VALUE_LEN);
    let unit = format!("task985-lz4-relocation-value-{index:04}-");
    let unit = unit.as_bytes();

    while value.len() + unit.len() <= VALUE_LEN {
        value.extend_from_slice(unit);
    }
    value.extend_from_slice(&unit[..VALUE_LEN - value.len()]);

    assert_eq!(value.len(), VALUE_LEN);
    value
}

#[cfg(feature = "lz4")]
fn make_key(index: usize) -> Vec<u8> {
    format!("key-{index:04}").into_bytes()
}

/// Sums the sizes of the numeric blob files in `<folder>/blobs`.
#[cfg(feature = "lz4")]
fn blob_disk_bytes(folder: &std::path::Path) -> u64 {
    let blobs_folder = folder.join("blobs");
    let mut total = 0u64;

    for entry in std::fs::read_dir(&blobs_folder).expect("blobs folder exists") {
        let entry = entry.expect("dir entry");
        if !entry.file_type().expect("file type").is_file() {
            continue;
        }

        let file_name = entry.file_name().to_string_lossy().to_string();
        if file_name.parse::<u64>().is_ok() {
            total += entry.metadata().expect("metadata").len();
        }
    }

    total
}

#[cfg(feature = "lz4")]
fn lz4_options() -> KvSeparationOptions {
    KvSeparationOptions::default()
        .compression(lsm_tree::CompressionType::Lz4)
        // Every value (even the tiny garbage key) goes into the value log.
        .separation_threshold(1)
        // Any fragmentation qualifies a blob file for rewrite.
        .staleness_threshold(0.000_000_1)
        .age_cutoff(1.0)
}

#[test]
#[cfg(feature = "lz4")]
fn blob_lz4_relocation_values_identical_after_reopen() -> lsm_tree::Result<()> {
    let folder = tempfile::tempdir()?;
    let path = folder.path().to_path_buf();

    let keys: Vec<Vec<u8>> = (0..VALUE_COUNT).map(make_key).collect();
    let values: Vec<Vec<u8>> = (0..VALUE_COUNT).map(make_value).collect();

    let original_compressed_bytes;
    let relocated_bytes;

    // Phase 1: write the 200 values plus one garbage blob that will make the
    // original blob file fragmented and therefore eligible for relocation.
    {
        let tree = lsm_tree::Config::new(
            &path,
            SequenceNumberCounter::default(),
            SequenceNumberCounter::default(),
        )
        .with_kv_separation(Some(lz4_options()))
        .open()?;

        for (key, value) in keys.iter().zip(values.iter()) {
            tree.insert(key, value, 0);
        }
        tree.insert(b"zz-garbage", b"garbage-blob-to-trigger-relocation", 0);

        tree.flush_active_memtable(0)?;
        assert_eq!(1, tree.table_count());
        assert_eq!(1, tree.blob_file_count());

        original_compressed_bytes = blob_disk_bytes(&path);
        assert!(original_compressed_bytes > 0);

        // Phase 2: delete the garbage key and flush the tombstone into a second
        // table so the first major compaction records fragmentation.
        tree.remove(b"zz-garbage", 1);
        tree.flush_active_memtable(0)?;

        // First major compaction drops the garbage indirection and publishes
        // the fragmentation map.
        tree.major_compact(u64::MAX, 1_000)?;

        // Second major compaction picks the fragmented blob file and relocates
        // all live blobs into a new LZ4-passthrough blob file.
        tree.major_compact(u64::MAX, 1_000)?;

        assert_eq!(1, tree.table_count());
        assert_eq!(1, tree.blob_file_count());

        // Values must be identical immediately after relocation (in-process).
        for (key, expected) in keys.iter().zip(values.iter()) {
            let actual = tree
                .get(key, SeqNo::MAX)?
                .unwrap_or_else(|| panic!("key {key:?} missing after relocation"));
            assert_eq!(
                &*actual, expected,
                "value mismatch after relocation for {key:?}"
            );
        }

        relocated_bytes = blob_disk_bytes(&path);
    }

    // Dropping the tree unlinks the superseded source blob file(s).
    assert!(
        relocated_bytes <= (original_compressed_bytes as f64 * 1.05) as u64,
        "relocated blob disk usage {relocated_bytes} exceeds 1.05x of the \
         original compressed result {original_compressed_bytes} \
         (ratio {:.4})",
        relocated_bytes as f64 / original_compressed_bytes as f64,
    );

    // Phase 3: reopen from disk. The relocated blob file's metadata must say
    // LZ4 so the reader decompresses the passed-through payload.
    {
        let tree = lsm_tree::Config::new(
            &path,
            SequenceNumberCounter::default(),
            SequenceNumberCounter::default(),
        )
        .with_kv_separation(Some(lz4_options()))
        .open()?;

        assert_eq!(1, tree.blob_file_count());

        let started = Instant::now();
        for (key, expected) in keys.iter().zip(values.iter()) {
            let actual = tree
                .get(key, SeqNo::MAX)?
                .unwrap_or_else(|| panic!("key {key:?} missing after reopen"));

            assert_eq!(
                &*actual,
                expected,
                "value mismatch after reopen for {key:?}: \
                 got {} bytes, expected {} bytes (compressed bytes leaked?)",
                actual.len(),
                expected.len(),
            );
        }
        let elapsed = started.elapsed();

        eprintln!(
            "task985: read {VALUE_COUNT} values (~{} MiB) after reopen in {elapsed:?}; \
             original blob bytes={original_compressed_bytes}, relocated={relocated_bytes} \
             (ratio {:.4})",
            values.iter().map(Vec::len).sum::<usize>() / (1024 * 1024),
            relocated_bytes as f64 / original_compressed_bytes as f64,
        );

        // Strict latency acceptance in optimized builds. In an unoptimized dev
        // build LZ4 itself is much slower; the project sets `[profile.dev]
        // opt-level = 1` to keep this representative, but guard the hard bound
        // to optimized configurations to avoid profile-dependent flakes.
        if !cfg!(debug_assertions) {
            assert!(
                elapsed <= MAX_READ_TIME,
                "reading {VALUE_COUNT} values after reopen took {elapsed:?}, \
                 exceeding {MAX_READ_TIME:?}"
            );
        } else {
            assert!(
                elapsed < Duration::from_millis(500),
                "debug read took {elapsed:?}, which indicates a pathological regression"
            );
        }
    }

    Ok(())
}

/// Same persistence check with `CompressionType::None`: passthrough relocation
/// must keep working when no compression is configured (the metadata tag is
/// `None` and payloads are copied unchanged).
#[test]
fn blob_relocation_none_compression_values_identical_after_reopen() -> lsm_tree::Result<()> {
    let folder = tempfile::tempdir()?;
    let path = folder.path().to_path_buf();

    let values: Vec<Vec<u8>> = (0..50)
        .map(|i| {
            format!("none-compression-value-{i:04}-")
                .repeat(400)
                .into_bytes()
        })
        .collect();
    let keys: Vec<Vec<u8>> = (0..values.len())
        .map(|i| format!("k{i:04}").into_bytes())
        .collect();

    let options = KvSeparationOptions::default()
        .compression(lsm_tree::CompressionType::None)
        .separation_threshold(1)
        .staleness_threshold(0.000_000_1)
        .age_cutoff(1.0);

    {
        let tree = lsm_tree::Config::new(
            &path,
            SequenceNumberCounter::default(),
            SequenceNumberCounter::default(),
        )
        .with_kv_separation(Some(options.clone()))
        .open()?;

        for (key, value) in keys.iter().zip(values.iter()) {
            tree.insert(key, value, 0);
        }
        tree.insert(b"zz-garbage", b"garbage", 0);
        tree.flush_active_memtable(0)?;

        tree.remove(b"zz-garbage", 1);
        tree.flush_active_memtable(0)?;

        tree.major_compact(u64::MAX, 1_000)?;
        tree.major_compact(u64::MAX, 1_000)?;

        for (key, expected) in keys.iter().zip(values.iter()) {
            let actual = tree.get(key, SeqNo::MAX)?.expect("exists");
            assert_eq!(&*actual, expected);
        }
    }

    {
        let tree = lsm_tree::Config::new(
            &path,
            SequenceNumberCounter::default(),
            SequenceNumberCounter::default(),
        )
        .with_kv_separation(Some(options))
        .open()?;

        for (key, expected) in keys.iter().zip(values.iter()) {
            let actual = tree.get(key, SeqNo::MAX)?.expect("exists after reopen");
            assert_eq!(&*actual, expected, "mismatch after reopen for {key:?}");
        }
    }

    Ok(())
}
