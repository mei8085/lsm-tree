// Copyright (c) 2024-present, fjall-rs
// This source code is licensed under both the Apache 2.0 and MIT License
// (found in the LICENSE-* files in the repository)

use crate::{
    memtable::Memtable,
    tree::sealed::SealedMemtables,
    version::{persist_version, Version},
    BlobFile, SeqNo, SequenceNumberCounter, Table,
};
use std::{collections::VecDeque, path::Path, sync::Arc};

/// A super version is a point-in-time snapshot of memtables and a [`Version`] (list of disk files)
#[derive(Clone)]
pub struct SuperVersion {
    /// Active memtable that is being written to
    #[doc(hidden)]
    pub active_memtable: Arc<Memtable>,

    /// Frozen memtables that are being flushed
    pub(crate) sealed_memtables: Arc<SealedMemtables>,

    /// Current tree version
    pub(crate) version: Version,

    pub(crate) seqno: SeqNo,

    /// Generation counter that is incremented by every `clear()`.
    ///
    /// Background jobs (flush, compaction, ingestion) capture this value before
    /// they start working and only commit their result if it still matches the
    /// latest super version. If it does not match, the tree was cleared while
    /// the job was running, and the job's output would resurrect pre-clear data.
    pub(crate) clear_epoch: u64,
}

pub struct SuperVersions(VecDeque<SuperVersion>);

impl SuperVersions {
    pub fn new(version: Version) -> Self {
        Self(
            vec![SuperVersion {
                active_memtable: Arc::new(Memtable::new(0)),
                sealed_memtables: Arc::default(),
                version,
                seqno: 0,
                clear_epoch: 0,
            }]
            .into(),
        )
    }

    /// Returns the clear-generation of the latest super version.
    #[must_use]
    pub fn clear_epoch(&self) -> u64 {
        self.latest_version().clear_epoch
    }

    pub fn memtable_size_sum(&self) -> u64 {
        let mut set = crate::HashMap::default();

        for super_version in &self.0 {
            set.entry(super_version.active_memtable.id)
                .and_modify(|bytes| *bytes += super_version.active_memtable.size())
                .or_insert_with(|| super_version.active_memtable.size());

            for sealed in super_version.sealed_memtables.iter() {
                set.entry(sealed.id)
                    .and_modify(|bytes| *bytes += sealed.size())
                    .or_insert_with(|| sealed.size());
            }
        }

        set.into_values().sum()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn free_list_len(&self) -> usize {
        self.len().saturating_sub(1)
    }

    pub fn maintenance(&mut self, folder: &Path, gc_watermark: SeqNo) -> crate::Result<()> {
        if gc_watermark == 0 {
            return Ok(());
        }

        if self.free_list_len() < 1 {
            return Ok(());
        }

        log::trace!("Running manifest GC with watermark={gc_watermark}");

        if let Some(hi_idx) = self.0.iter().rposition(|x| x.seqno < gc_watermark) {
            for _ in 0..hi_idx {
                let Some(head) = self.0.front() else {
                    break;
                };

                log::trace!(
                    "Removing version #{} (seqno={})",
                    head.version.id(),
                    head.seqno,
                );

                let path = folder.join(format!("v{}", head.version.id()));
                if path.try_exists()? {
                    std::fs::remove_file(path)?;
                }

                self.0.pop_front();
            }
        }

        log::trace!("Manifest GC done, version length now {}", self.0.len());

        Ok(())
    }

    /// Modifies the level manifest atomically, but only if the clear-generation
    /// still matches `epoch`.
    ///
    /// Background jobs capture the epoch before they start working. If a
    /// `clear()` occurred while the job was running, `epoch` is stale and the
    /// transition is dropped, preventing pre-clear data from being resurrected.
    ///
    /// Returns `true` if the transition was applied.
    pub(crate) fn upgrade_version_if_epoch<
        F: FnOnce(&SuperVersion) -> crate::Result<SuperVersion>,
    >(
        &mut self,
        tree_path: &Path,
        epoch: u64,
        f: F,
        seqno: SeqNo,
        visible_seqno: &SequenceNumberCounter,
    ) -> crate::Result<bool> {
        if self.clear_epoch() != epoch {
            log::debug!(
                "Discarding stale version transition: clear_epoch={epoch} is no longer current ({})",
                self.clear_epoch(),
            );
            return Ok(false);
        }

        let mut next_version = f(&self.latest_version())?;
        next_version.seqno = seqno;
        next_version.clear_epoch = epoch;

        log::trace!("Next version seqno={}", next_version.seqno);

        persist_version(tree_path, &next_version.version)?;
        self.append_version(next_version);

        visible_seqno.fetch_max(seqno + 1);

        Ok(true)
    }

    /// Atomically installs a post-clear super version, bumping the clear-generation.
    ///
    /// Any background job that captured the previous generation will have its
    /// commit dropped (see [`Self::upgrade_version_if_epoch`]).
    ///
    /// Returns all tables and blob files that were referenced by the latest
    /// version before the clear, so the caller can delete them from disk.
    pub(crate) fn clear_with<F: FnOnce(&SuperVersion) -> crate::Result<SuperVersion>>(
        &mut self,
        tree_path: &Path,
        f: F,
        seqno: &SequenceNumberCounter,
        visible_seqno: &SequenceNumberCounter,
    ) -> crate::Result<(Vec<Table>, Vec<BlobFile>)> {
        let clear_epoch = self.clear_epoch().wrapping_add(1);
        let next_seqno = seqno.next();

        let previous = self.latest_version();

        let mut next_version = f(&previous)?;
        next_version.seqno = next_seqno;
        next_version.clear_epoch = clear_epoch;

        log::trace!(
            "Clear installed version {} with seqno={}, clear_epoch={clear_epoch}",
            next_version.version.id(),
            next_version.seqno,
        );

        persist_version(tree_path, &next_version.version)?;
        self.append_version(next_version);

        visible_seqno.fetch_max(next_seqno + 1);

        Ok((
            previous.version.iter_tables().cloned().collect(),
            previous.version.blob_files.iter().cloned().collect(),
        ))
    }

    pub fn append_version(&mut self, version: SuperVersion) {
        self.0.push_back(version);
    }

    pub fn replace_latest_version(&mut self, version: SuperVersion) {
        if self.0.pop_back().is_some() {
            self.0.push_back(version);
        }
    }

    pub fn latest_version(&self) -> SuperVersion {
        #[expect(clippy::expect_used, reason = "SuperVersion is expected to exist")]
        self.0
            .iter()
            .last()
            .cloned()
            .expect("should always have a SuperVersion")
    }

    pub fn get_version_for_snapshot(&self, seqno: SeqNo) -> SuperVersion {
        if seqno == 0 {
            #[expect(clippy::expect_used, reason = "SuperVersion is expected to exist")]
            return self
                .0
                .front()
                .cloned()
                .expect("should always find a SuperVersion");
        }

        let version = self
            .0
            .iter()
            .rev()
            .find(|version| version.seqno < seqno)
            .cloned();

        if version.is_none() {
            log::error!("Failed to find a SuperVersion for snapshot with seqno={seqno}");
            log::error!("SuperVersions:");

            for version in self.0.iter().rev() {
                log::error!("-> {}, seqno={}", version.version.id(), version.seqno);
            }
        }

        #[expect(clippy::expect_used, reason = "SuperVersion is expected to exist")]
        version.expect("should always find a SuperVersion")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_log::test;

    #[test]
    fn super_version_gc_above_watermark() -> crate::Result<()> {
        let mut history = SuperVersions(
            vec![
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 0,
                    clear_epoch: 0,
                },
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 1,
                    clear_epoch: 0,
                },
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 2,
                    clear_epoch: 0,
                },
            ]
            .into(),
        );

        history.maintenance(Path::new("."), 0)?;

        assert_eq!(history.free_list_len(), 2);

        Ok(())
    }

    #[test]
    fn super_version_gc_below_watermark_simple() -> crate::Result<()> {
        let mut history = SuperVersions(
            vec![
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 0,
                    clear_epoch: 0,
                },
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 1,
                    clear_epoch: 0,
                },
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 2,
                    clear_epoch: 0,
                },
            ]
            .into(),
        );

        history.maintenance(Path::new("."), 3)?;

        assert_eq!(history.len(), 1);

        Ok(())
    }

    #[test]
    fn super_version_gc_below_watermark_simple_2() -> crate::Result<()> {
        let mut history = SuperVersions(
            vec![
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 0,
                    clear_epoch: 0,
                },
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 1,
                    clear_epoch: 0,
                },
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 2,
                    clear_epoch: 0,
                },
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 8,
                    clear_epoch: 0,
                },
            ]
            .into(),
        );

        history.maintenance(Path::new("."), 3)?;

        assert_eq!(history.len(), 2);

        Ok(())
    }

    #[test]
    fn super_version_gc_below_watermark_keep() -> crate::Result<()> {
        let mut history = SuperVersions(
            vec![
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 0,
                    clear_epoch: 0,
                },
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 8,
                    clear_epoch: 0,
                },
            ]
            .into(),
        );

        history.maintenance(Path::new("."), 3)?;

        assert_eq!(history.len(), 2);

        Ok(())
    }

    #[test]
    fn super_version_gc_below_watermark_shadowed() -> crate::Result<()> {
        let mut history = SuperVersions(
            vec![
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 0,
                    clear_epoch: 0,
                },
                SuperVersion {
                    active_memtable: Arc::new(Memtable::new(0)),
                    sealed_memtables: Arc::default(),
                    version: Version::new(0, crate::TreeType::Standard),
                    seqno: 2,
                    clear_epoch: 0,
                },
            ]
            .into(),
        );

        history.maintenance(Path::new("."), 3)?;

        assert_eq!(history.len(), 1);

        Ok(())
    }

    #[test]
    fn clear_epoch_bumps_and_invalidates_stale_commits() -> crate::Result<()> {
        let folder = tempfile::tempdir()?;
        let seqno = SequenceNumberCounter::default();
        let visible_seqno = SequenceNumberCounter::default();

        let mut history = SuperVersions::new(Version::new(0, crate::TreeType::Standard));
        let epoch_before = history.clear_epoch();
        assert_eq!(0, epoch_before);

        // A transition captured before the clear is applied...
        assert!(history.upgrade_version_if_epoch(
            folder.path(),
            epoch_before,
            |v| {
                let mut copy = v.clone();
                copy.version = Version::new(v.version.id() + 1, crate::TreeType::Standard);
                Ok(copy)
            },
            seqno.next(),
            &visible_seqno,
        )?);

        // ...then a clear bumps the generation.
        history.clear_with(
            folder.path(),
            |v| {
                let mut copy = v.clone();
                copy.version = Version::new(v.version.id() + 1, crate::TreeType::Standard);
                Ok(copy)
            },
            &seqno,
            &visible_seqno,
        )?;
        assert_eq!(epoch_before + 1, history.clear_epoch());

        // A commit using the stale generation is dropped.
        assert!(!history.upgrade_version_if_epoch(
            folder.path(),
            epoch_before,
            |v| {
                let mut copy = v.clone();
                copy.version = Version::new(v.version.id() + 1, crate::TreeType::Standard);
                Ok(copy)
            },
            seqno.next(),
            &visible_seqno,
        )?);

        // A commit using the current generation is applied.
        let epoch_now = history.clear_epoch();
        assert!(history.upgrade_version_if_epoch(
            folder.path(),
            epoch_now,
            |v| {
                let mut copy = v.clone();
                copy.version = Version::new(v.version.id() + 1, crate::TreeType::Standard);
                Ok(copy)
            },
            seqno.next(),
            &visible_seqno,
        )?);

        Ok(())
    }
}
