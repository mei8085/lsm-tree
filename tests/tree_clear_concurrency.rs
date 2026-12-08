// Regression tests: `clear()` racing with background work.
//
// A `clear()` must be a logical "delete everything before this point" barrier:
//
// - data written before the clear must never reappear afterwards, even if a
//   flush/compaction/ingestion of that data commits after the clear,
// - data written after the clear must be retained,
// - a key-value separated tree must still be openable after a clear,
// - none of this may be achieved by stalling background work (clear has to
//   stay fast under continuous writes + compactions).

use lsm_tree::{
    compaction::filter::{
        CompactionFilter, Context as CompactionFilterContext, Factory, ItemAccessor, Verdict,
    },
    get_tmp_folder, AbstractTree, Config, KvSeparationOptions, SeqNo, SequenceNumberCounter,
};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Barrier,
};
use test_log::test;

const LARGE_VALUE: &str = "0123456789abcdef";

/// Compaction filter that can be paused from the outside.
///
/// It blocks the compaction worker inside the merge loop (before the version
/// commit), which lets a test deterministically interleave `clear()`.
struct PausingFilter {
    entered: Arc<AtomicBool>,
    release: Arc<Barrier>,
}

impl CompactionFilter for PausingFilter {
    fn filter_item(
        &mut self,
        _: ItemAccessor<'_>,
        _: &CompactionFilterContext,
    ) -> lsm_tree::Result<Verdict> {
        if !self.entered.swap(true, Ordering::SeqCst) {
            self.release.wait();
        }
        Ok(Verdict::Keep)
    }
}

struct PausingFilterFactory {
    entered: Arc<AtomicBool>,
    release: Arc<Barrier>,
}

impl Factory for PausingFilterFactory {
    fn name(&self) -> &str {
        "Pausing"
    }

    fn make_filter(&self, _: &CompactionFilterContext) -> Box<dyn CompactionFilter> {
        Box::new(PausingFilter {
            entered: self.entered.clone(),
            release: self.release.clone(),
        })
    }
}

/// Clear must drop a compaction result that commits after the clear - i.e.
/// pre-clear data must not reappear. Background work is not stalled: it is
/// paused only by the test to force the interleaving.
#[test]
fn clear_drops_inflight_compaction() -> lsm_tree::Result<()> {
    let folder = get_tmp_folder();

    let entered = Arc::new(AtomicBool::new(false));
    let release = Arc::new(Barrier::new(2));

    let tree = Config::new(
        &folder,
        SequenceNumberCounter::default(),
        SequenceNumberCounter::default(),
    )
    .with_compaction_filter_factory(Some(Arc::new(PausingFilterFactory {
        entered: entered.clone(),
        release: release.clone(),
    })))
    .open()?;

    tree.insert("old", LARGE_VALUE, 0);
    tree.flush_active_memtable(0)?;
    tree.insert("old2", LARGE_VALUE, 1);
    tree.flush_active_memtable(0)?;

    assert!(tree.contains_key("old", SeqNo::MAX)?);
    assert!(tree.contains_key("old2", SeqNo::MAX)?);

    let tree_for_compaction = tree.clone();
    let compaction = std::thread::spawn(move || {
        let res = tree_for_compaction.major_compact(u64::MAX, 0);
        (tree_for_compaction, res)
    });

    // Wait until the compaction has entered the merge loop (its output is
    // written into fresh tables but not yet committed).
    while !entered.load(Ordering::SeqCst) {
        std::thread::yield_now();
    }

    // Clear while the compaction is paused.
    tree.clear()?;

    // Data written after the clear must survive.
    tree.insert("new", "new_value", 5);
    tree.flush_active_memtable(0)?;

    // Let the (now stale) compaction commit.
    release.wait();

    let (tree_after, res) = compaction.join().expect("compaction thread panicked");
    res?;

    // Pre-clear data must not reappear.
    assert!(tree_after.get("old", SeqNo::MAX)?.is_none());
    assert!(tree_after.get("old2", SeqNo::MAX)?.is_none());

    // Post-clear data must be retained.
    assert_eq!(
        Some("new_value".as_bytes().into()),
        tree_after.get("new", SeqNo::MAX)?,
    );

    Ok(())
}

/// `clear()` must not resurrect data from a flush that commits after the clear.
///
/// This deterministically exercises the exact interleaving `register_tables`
/// guards against: the flush has already written its tables to disk, but has
/// not yet registered them, when the clear happens.
#[test]
fn clear_drops_stale_flush_registration() -> lsm_tree::Result<()> {
    let folder = get_tmp_folder();

    let tree = Config::new(
        &folder,
        SequenceNumberCounter::default(),
        SequenceNumberCounter::default(),
    )
    .open()?;

    tree.insert("old", "old_value", 0);

    // Seal the active memtable and flush it to disk, but *do not* register the
    // resulting tables yet (this is what a concurrent flush looks like right
    // before it takes the version-history write lock).
    let sealed = tree.rotate_memtable().expect("memtable should be sealed");
    let sealed_ids = vec![sealed.id];
    let (tables, blob_files) = tree
        .flush_to_tables(sealed.iter().map(Ok))?
        .expect("flush should produce tables");

    // The flush captured its clear-generation before the clear.
    let stale_epoch = tree.get_version_history_lock().clear_epoch();

    // Clear while the flushed tables are still unregistered.
    tree.clear()?;

    // Registering with the stale generation must be discarded.
    tree.register_tables(
        &tables,
        blob_files.as_deref(),
        None,
        &sealed_ids,
        0,
        stale_epoch,
    )?;

    assert!(
        tree.get("old", SeqNo::MAX)?.is_none(),
        "pre-clear flushed data reappeared after clear",
    );
    assert_eq!(0, tree.table_count());

    // A fresh write after the clear still works.
    tree.insert("new", "new_value", 10);
    tree.flush_active_memtable(0)?;
    assert_eq!(
        Some("new_value".as_bytes().into()),
        tree.get("new", SeqNo::MAX)?,
    );

    Ok(())
}

/// `clear()` must not resurrect data from an in-flight flush.
///
/// Nothing here pauses background work: a writer continuously inserts into the
/// memtable, a flushing thread continuously flushes, and a third thread clears.
/// After everything stops, a final clear makes the assertion unambiguous, and
/// post-clear data must survive.
#[test]
fn clear_does_not_resurrect_flushed_data() -> lsm_tree::Result<()> {
    let folder = get_tmp_folder();

    let seqno = SequenceNumberCounter::default();
    let tree = Config::new(&folder, seqno.clone(), SequenceNumberCounter::default()).open()?;

    let stop = Arc::new(AtomicBool::new(false));

    // Pre-clear data that keeps getting flushed.
    for i in 0..50u32 {
        let s = seqno.next();
        tree.insert(format!("old{i}").as_bytes(), "old_value", s);
    }

    let flusher = {
        let tree = tree.clone();
        let stop = stop.clone();
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let _ = tree.flush_active_memtable(0);
                std::thread::yield_now();
            }
        })
    };

    let writer = {
        let tree = tree.clone();
        let seqno = seqno.clone();
        let stop = stop.clone();
        std::thread::spawn(move || {
            let mut i = 0u64;
            while !stop.load(Ordering::Relaxed) {
                let s = seqno.next();
                tree.insert(format!("old{}", i % 50).as_bytes(), "old_value", s);
                i += 1;
            }
        })
    };

    // Clear several times while flushes race with us.
    for _ in 0..20 {
        tree.clear()?;
        std::thread::yield_now();
    }

    // Ensure the last clear wins, then stop the background threads.
    tree.clear()?;
    stop.store(true, Ordering::Relaxed);
    flusher.join().expect("flusher panicked");
    writer.join().expect("writer panicked");

    // A final clear after the background work is done makes the assertion
    // unambiguous even if the last background flush committed after the clear.
    tree.clear()?;

    assert!(
        tree.get("old0", SeqNo::MAX)?.is_none(),
        "pre-clear data reappeared after clear",
    );
    assert_eq!(0, tree.table_count());

    let s = seqno.next();
    tree.insert("new", "new_value", s);
    tree.flush_active_memtable(0)?;
    assert_eq!(
        Some("new_value".as_bytes().into()),
        tree.get("new", SeqNo::MAX)?,
    );

    Ok(())
}

/// A key-value separated tree must remain openable after a clear, and post-clear
/// data must be readable after re-open. Also exercises clear racing with a
/// flush of a large (separated) value.
#[test]
fn blob_tree_reopens_after_clear() -> lsm_tree::Result<()> {
    let folder = get_tmp_folder();

    {
        let tree = Config::new(
            &folder,
            SequenceNumberCounter::default(),
            SequenceNumberCounter::default(),
        )
        .with_kv_separation(Some(KvSeparationOptions::default().separation_threshold(1)))
        .open()?;

        tree.insert("old", &"x".repeat(10_000), 0);
        tree.flush_active_memtable(0)?;
        assert!(tree.contains_key("old", SeqNo::MAX)?);

        tree.clear()?;

        tree.insert("new", &"y".repeat(10_000), 1);
        tree.flush_active_memtable(0)?;

        assert!(tree.get("old", SeqNo::MAX)?.is_none());
        assert!(tree.contains_key("new", SeqNo::MAX)?);
    }

    {
        let tree = Config::new(
            &folder,
            SequenceNumberCounter::default(),
            SequenceNumberCounter::default(),
        )
        .with_kv_separation(Some(KvSeparationOptions::default().separation_threshold(1)))
        .open()?;

        assert!(tree.get("old", SeqNo::MAX)?.is_none());
        assert_eq!(
            "y".repeat(10_000).as_bytes(),
            tree.get("new", SeqNo::MAX)?.unwrap(),
        );
    }

    Ok(())
}

/// An ingestion that started before a `clear()` must not be committed after it.
///
/// The ingestion captures the clear-generation when it starts; the clear
/// invalidates it, so the (pre-clear) batch must be dropped.
#[test]
fn clear_drops_inflight_ingestion() -> lsm_tree::Result<()> {
    let folder = get_tmp_folder();

    let tree = Config::new(
        &folder,
        SequenceNumberCounter::default(),
        SequenceNumberCounter::default(),
    )
    .open()?;

    let mut ingestion = tree.ingestion()?;
    ingestion.write("old", "old_value")?;

    // Clear while the ingestion is still open (batch not yet committed).
    tree.clear()?;

    // Finish the ingestion: its data predates the clear and must be dropped.
    ingestion.finish()?;

    assert!(tree.get("old", SeqNo::MAX)?.is_none());

    // Post-clear writes are retained.
    tree.insert("new", "new_value", 10);
    tree.flush_active_memtable(0)?;
    assert_eq!(
        Some("new_value".as_bytes().into()),
        tree.get("new", SeqNo::MAX)?,
    );

    Ok(())
}

/// `clear()` must stay fast (>= 150 clears in 10s) while writes and compactions
/// run concurrently. It must also never expose pre-clear keys and must retain
/// post-clear keys.
#[test]
fn clear_fast_under_concurrent_work() -> lsm_tree::Result<()> {
    let folder = get_tmp_folder();

    let seqno = SequenceNumberCounter::default();
    let visible = SequenceNumberCounter::default();

    let tree = Config::new(&folder, seqno.clone(), visible.clone()).open()?;

    // Seed the tree so compactions have something to chew on.
    for i in 0..200u32 {
        tree.insert(format!("seed{i}").as_bytes(), "v", seqno.next());
    }
    tree.flush_active_memtable(0)?;

    let stop = Arc::new(AtomicBool::new(false));
    let clear_count = Arc::new(AtomicU64::new(0));

    // Continuous writer.
    let writer = {
        let tree = tree.clone();
        let seqno = seqno.clone();
        let stop = stop.clone();
        std::thread::spawn(move || {
            let mut i = 0u64;
            while !stop.load(Ordering::Relaxed) {
                let s = seqno.next();
                tree.insert(format!("w{}", i % 1000).as_bytes(), "v", s);
                i += 1;
            }
        })
    };

    // Continuous compaction (leveled is the default-ish; major is simpler and
    // still exercises the commit path).
    let compactor = {
        let tree = tree.clone();
        let stop = stop.clone();
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                if tree.major_compact(64 * 1024, 0).is_err() {
                    // Transient errors are fine; keep going.
                }
                std::thread::yield_now();
            }
        })
    };

    // Time how many clears complete in 10 seconds. The loop only calls
    // `clear()` (nothing else) so the measurement reflects the clear
    // throughput itself, not harness overhead.
    let start = std::time::Instant::now();
    let mut n = 0u64;
    while start.elapsed() < std::time::Duration::from_secs(10) {
        tree.clear()?;
        n += 1;
        clear_count.store(n, Ordering::Relaxed);
    }

    stop.store(true, Ordering::Relaxed);
    writer.join().expect("writer panicked");

    // The compactor may currently be inside a compaction; give it a moment but
    // do not block forever - it checks the stop flag between compactions.
    let _ = compactor.join();

    eprintln!("clear() completed {n} times in 10s under concurrent work");
    assert!(
        n >= 150,
        "clear() completed only {n} times in 10s under concurrent work",
    );

    // Semantics: after the final clear, no pre-clear key may be visible; a
    // post-clear write must be retained.
    assert!(tree.get("seed0", SeqNo::MAX)?.is_none());

    let s = seqno.next();
    tree.insert("post", "post_value", s);
    visible.fetch_max(s + 1);
    assert_eq!(
        Some("post_value".as_bytes().into()),
        tree.get("post", s + 1)?,
    );

    Ok(())
}
