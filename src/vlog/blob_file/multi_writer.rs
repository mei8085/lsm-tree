// Copyright (c) 2024-present, fjall-rs
// This source code is licensed under both the Apache 2.0 and MIT License
// (found in the LICENSE-* files in the repository)

use super::writer::Writer;
use crate::{
    file_accessor::FileAccessor,
    vlog::{
        blob_file::{Inner as BlobFileInner, Metadata},
        ValueHandle,
    },
    BlobFile, CompressionType, DescriptorTable, SeqNo, SequenceNumberCounter, TreeId,
};
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Arc},
};

/// Blob file writer, may write multiple blob files
pub struct MultiWriter {
    folder: PathBuf,
    target_size: u64,

    active_writer: Writer,

    results: Vec<BlobFile>,

    id_generator: SequenceNumberCounter,

    compression: CompressionType,

    /// When `true`, relocated blobs are copied verbatim (already compressed)
    /// instead of being compressed again. The compression type is still
    /// recorded in every created blob file's metadata.
    passthrough: bool,

    tree_id: TreeId,
    descriptor_table: Option<Arc<DescriptorTable>>,
}

impl MultiWriter {
    /// Initializes a new blob file writer.
    ///
    /// # Errors
    ///
    /// Will return `Err` if an IO error occurs.
    #[doc(hidden)]
    pub fn new<P: AsRef<Path>>(
        id_generator: SequenceNumberCounter,
        folder: P,
        tree_id: TreeId,
        descriptor_table: Option<Arc<DescriptorTable>>,
    ) -> crate::Result<Self> {
        let folder = folder.as_ref();

        let blob_file_id = id_generator.next();
        let blob_file_path = folder.join(blob_file_id.to_string());

        Ok(Self {
            id_generator,
            folder: folder.into(),
            target_size: 64 * 1_024 * 1_024,

            active_writer: Writer::new(blob_file_path, blob_file_id, tree_id)?,

            results: Vec::new(),

            compression: CompressionType::None,
            passthrough: false,

            tree_id,
            descriptor_table,
        })
    }

    /// Sets the blob file target size.
    #[must_use]
    pub fn use_target_size(mut self, bytes: u64) -> Self {
        self.target_size = bytes;
        self
    }

    /// Sets the compression method recorded in blob file metadata, but does not
    /// actually compress blobs: the bytes written via [`MultiWriter::write_raw`]
    /// are already encoded with `compression` and are passed through verbatim.
    ///
    /// This is used in garbage collection / blob relocation to copy
    /// already-compressed blobs without recompressing them (which could change
    /// the on-disk size), while still persisting the correct compression tag
    /// so the relocated blobs are decoded correctly after a reopen.
    pub(crate) fn use_passthrough_compression(mut self, compression: CompressionType) -> Self {
        assert_eq!(self.compression, CompressionType::None);
        self.compression = compression;
        self.passthrough = true;
        self.active_writer = self.active_writer.use_passthrough_compression(compression);
        self
    }

    /// Sets the compression method.
    #[must_use]
    #[doc(hidden)]
    pub fn use_compression(mut self, compression: CompressionType) -> Self {
        self.compression.clone_from(&compression);
        self.active_writer.compression = compression;
        self
    }

    /// Sets up a new writer for the next blob file.
    fn rotate(&mut self) -> crate::Result<()> {
        log::debug!("Rotating blob file writer");

        let new_blob_file_id = self.id_generator.next();
        let blob_file_path = self.folder.join(new_blob_file_id.to_string());

        let new_writer = Writer::new(blob_file_path, new_blob_file_id, self.tree_id)?;
        let new_writer = if self.passthrough {
            new_writer.use_passthrough_compression(self.compression)
        } else {
            new_writer.use_compression(self.compression)
        };

        let old_writer = std::mem::replace(&mut self.active_writer, new_writer);
        let blob_file = Self::consume_writer(old_writer, self.descriptor_table.clone())?;
        self.results.extend(blob_file);

        Ok(())
    }

    fn consume_writer(
        writer: Writer,
        descriptor_table: Option<Arc<DescriptorTable>>,
    ) -> crate::Result<Option<BlobFile>> {
        if writer.item_count > 0 {
            let blob_file_id = writer.blob_file_id;
            let path = writer.path.clone();

            log::debug!(
                "Created blob file #{blob_file_id:?} ({} items, {} userdata bytes)",
                writer.item_count,
                writer.uncompressed_bytes,
            );

            let tree_id = writer.tree_id;

            let (metadata, checksum) = writer.finish()?;

            let file = Arc::new(File::open(&path)?);
            let file_accessor = descriptor_table.map_or(FileAccessor::File(file.clone()), |dt| {
                FileAccessor::DescriptorTable(dt)
            });
            file_accessor.insert_for_blob_file((tree_id, blob_file_id).into(), file);

            let blob_file = BlobFile(Arc::new(BlobFileInner {
                checksum,
                tree_id,
                path,
                is_deleted: AtomicBool::new(false),
                id: blob_file_id,
                file_accessor,
                meta: Metadata {
                    id: blob_file_id,
                    created_at: crate::time::unix_timestamp().as_nanos(),
                    item_count: metadata.item_count,
                    total_compressed_bytes: metadata.total_compressed_bytes,
                    total_uncompressed_bytes: metadata.total_uncompressed_bytes,
                    key_range: metadata.key_range.clone(),

                    // The metadata encoded into the file by `writer.finish()`
                    // already carries the correct compression (also in
                    // passthrough/relocation mode), so the in-memory view and
                    // the view after recovery stay consistent.
                    compression: metadata.compression,
                },
            }));

            Ok(Some(blob_file))
        } else {
            log::debug!(
                "Blob file writer at {} has written no data, deleting empty blob file",
                writer.path.display(),
            );

            if let Err(e) = std::fs::remove_file(&writer.path) {
                log::warn!(
                    "Could not delete empty blob file at {}: {e:?}",
                    writer.path.display(),
                );
            }

            Ok(None)
        }
    }

    /// Writes an item.
    ///
    /// Returns the [`ValueHandle`] of the written blob.
    ///
    /// # Errors
    ///
    /// Will return `Err` if an IO error occurs.
    pub fn write(&mut self, key: &[u8], seqno: SeqNo, value: &[u8]) -> crate::Result<ValueHandle> {
        let target_size = self.target_size;

        // Write actual value into blob file
        let writer = &mut self.active_writer;

        let offset = writer.offset();
        let on_disk_value_len = writer.write(key, seqno, value)?;

        let handle = ValueHandle {
            blob_file_id: writer.blob_file_id(),
            offset,
            on_disk_size: on_disk_value_len,
        };

        // Check for blob file size target, maybe rotate to next writer
        if writer.offset() >= target_size {
            self.rotate()?;
        }

        Ok(handle)
    }

    pub(crate) fn write_raw(
        &mut self,
        key: &[u8],
        seqno: SeqNo,
        value: &[u8],
        uncompressed_len: u32,
    ) -> crate::Result<ValueHandle> {
        let target_size = self.target_size;

        // Write actual value into blob file
        let writer = &mut self.active_writer;

        let offset = writer.offset();
        let on_disk_value_len = writer.write_raw(key, seqno, value, uncompressed_len)?;

        let handle = ValueHandle {
            blob_file_id: writer.blob_file_id(),
            offset,
            on_disk_size: on_disk_value_len,
        };

        // Check for blob file size target, maybe rotate to next writer
        if writer.offset() >= target_size {
            self.rotate()?;
        }

        Ok(handle)
    }

    pub(crate) fn finish(mut self) -> crate::Result<Vec<BlobFile>> {
        let blob_file = Self::consume_writer(self.active_writer, self.descriptor_table.clone())?;
        self.results.extend(blob_file);
        Ok(self.results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "lz4")]
    use crate::vlog::blob_file::meta::Metadata;
    use crate::vlog::blob_file::reader::Reader;
    use test_log::test;

    /// Relocation passes already-compressed LZ4 payloads through verbatim.
    /// The compression tag must be persisted in every created blob file's
    /// metadata (including files produced by rotation), otherwise recovery
    /// reads the raw compressed bytes as if they were uncompressed.
    #[test]
    #[cfg(feature = "lz4")]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "test payloads are far below u32::MAX"
    )]
    fn passthrough_lz4_metadata_is_persisted_across_rotation() -> crate::Result<()> {
        let dir = tempfile::tempdir()?;

        let mut writer = MultiWriter::new(SequenceNumberCounter::default(), dir.path(), 0, None)?
            .use_target_size(4_096)
            .use_passthrough_compression(CompressionType::Lz4);

        let originals: Vec<Vec<u8>> = (0..60)
            .map(|i| {
                format!("passthrough-relocation-value-{i:03}-")
                    .repeat(250)
                    .into_bytes()
            })
            .collect();

        let mut written = Vec::new();

        for (i, original) in originals.iter().enumerate() {
            // The scanner hands relocation the source file's on-disk payload,
            // i.e. already LZ4-compressed bytes.
            let compressed = lz4_flex::compress(original);
            let key = format!("k{i:03}");

            let handle = writer.write_raw(key.as_bytes(), 0, &compressed, original.len() as u32)?;

            assert_eq!(handle.on_disk_size as usize, compressed.len());
            written.push((key, handle, compressed.len()));
        }

        let files = writer.finish()?;
        assert!(
            files.len() >= 2,
            "expected rotation into multiple blob files"
        );

        for blob_file in &files {
            // In-memory metadata used by live reads...
            assert_eq!(blob_file.0.meta.compression, CompressionType::Lz4);

            // ...and the metadata section persisted to disk, which is what
            // `recover_blob_files` reads after a reopen.
            let file = std::fs::File::open(blob_file.path())?;
            let reader = sfa::Reader::new(blob_file.path())?;
            let toc = reader.toc();
            let meta_section = toc.section(b"meta").ok_or(crate::Error::Unrecoverable)?;
            let metadata_slice =
                crate::file::read_exact(&file, meta_section.pos(), meta_section.len() as usize)?;
            let persisted = Metadata::from_slice(&metadata_slice)?;
            assert_eq!(persisted.compression, CompressionType::Lz4);
        }

        // Every relocated handle must decode back to the original value.
        for ((key, handle, compressed_len), original) in written.iter().zip(originals.iter()) {
            let blob_file = files
                .iter()
                .find(|f| f.id() == handle.blob_file_id)
                .ok_or(crate::Error::Unrecoverable)?;

            let file = std::fs::File::open(blob_file.path())?;
            let value = Reader::new(blob_file, &file).get(key.as_bytes(), handle)?;

            assert_eq!(&*value, original);
            assert_eq!(handle.on_disk_size as usize, *compressed_len);
        }

        Ok(())
    }

    /// Without compression, passthrough relocation is a plain byte copy and the
    /// persisted metadata must still tag the file as uncompressed.
    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "test payload is far below u32::MAX"
    )]
    fn passthrough_none_metadata_is_persisted() -> crate::Result<()> {
        let dir = tempfile::tempdir()?;

        let mut writer = MultiWriter::new(SequenceNumberCounter::default(), dir.path(), 0, None)?
            .use_passthrough_compression(CompressionType::None);

        let payload = b"plain uncompressed relocation payload".repeat(100);
        let handle = writer.write_raw(b"k", 0, &payload, payload.len() as u32)?;
        let files = writer.finish()?;
        let blob_file = files.first().ok_or(crate::Error::Unrecoverable)?;

        assert_eq!(blob_file.0.meta.compression, CompressionType::None);

        let file = std::fs::File::open(blob_file.path())?;
        let value = Reader::new(blob_file, &file).get(b"k", &handle)?;
        assert_eq!(&*value, &payload);

        Ok(())
    }
}
