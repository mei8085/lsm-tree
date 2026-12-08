use lsm_tree::{get_tmp_folder, AbstractTree, SeqNo, SequenceNumberCounter};
use test_log::test;

/// Regression test: consecutive flushes whose L0 tables have overlapping key
/// ranges must not cause point reads to return a stale value.
///
/// Flush 1 writes [a, e], flush 2 writes [d, j] (overlaps flush 1), flush 3
/// writes [f, h] (overlaps flush 2, but is disjoint from flush 1). A broken
/// run optimization would merge flush 3's table into flush 1's run *behind*
/// flush 2's run, so a point read of "f" stopped at flush 2's table and
/// returned the old value, while range scans (which merge by seqno) saw the
/// new one.
#[test]
fn tree_l0_overlapping_point_read_shadowing() -> lsm_tree::Result<()> {
    let folder = get_tmp_folder();

    {
        let tree = lsm_tree::Config::new(
            &folder,
            SequenceNumberCounter::default(),
            SequenceNumberCounter::default(),
        )
        .open()?;

        // Flush 1: key range [a, e]
        tree.insert("a", "a1", 0);
        tree.insert("e", "e1", 1);
        tree.flush_active_memtable(0)?;

        // Flush 2: key range [d, j], overlaps flush 1
        tree.insert("d", "d2", 2);
        tree.insert("f", "f2", 3);
        tree.insert("j", "j2", 4);
        tree.flush_active_memtable(0)?;

        // Flush 3: key range [f, h], overlaps flush 2, disjoint from flush 1
        tree.insert("f", "f3", 5);
        tree.insert("h", "h3", 6);
        tree.flush_active_memtable(0)?;

        // Point reads must see the newest visible value...
        assert_eq!(b"f3", &*tree.get("f", SeqNo::MAX)?.unwrap());
        assert_eq!(b"h3", &*tree.get("h", SeqNo::MAX)?.unwrap());
        assert_eq!(b"d2", &*tree.get("d", SeqNo::MAX)?.unwrap());
        assert_eq!(b"j2", &*tree.get("j", SeqNo::MAX)?.unwrap());
        assert_eq!(b"a1", &*tree.get("a", SeqNo::MAX)?.unwrap());
        assert_eq!(b"e1", &*tree.get("e", SeqNo::MAX)?.unwrap());

        // ...consistent with what a range scan sees
        let items = tree
            .range("f"..="h", SeqNo::MAX, None)
            .flat_map(lsm_tree::Guard::into_inner)
            .collect::<Vec<_>>();
        assert_eq!(
            vec![
                (b"f".to_vec(), b"f3".to_vec()),
                (b"h".to_vec(), b"h3".to_vec()),
            ],
            items
                .into_iter()
                .map(|(k, v)| (k.to_vec(), v.to_vec()))
                .collect::<Vec<(Vec<u8>, Vec<u8>)>>(),
        );
    }

    // The invariant must still hold after reopening the tree
    {
        let tree = lsm_tree::Config::new(
            &folder,
            SequenceNumberCounter::default(),
            SequenceNumberCounter::default(),
        )
        .open()?;

        assert_eq!(b"f3", &*tree.get("f", SeqNo::MAX)?.unwrap());
        assert_eq!(b"h3", &*tree.get("h", SeqNo::MAX)?.unwrap());
        assert_eq!(b"d2", &*tree.get("d", SeqNo::MAX)?.unwrap());
        assert_eq!(b"j2", &*tree.get("j", SeqNo::MAX)?.unwrap());
        assert_eq!(b"a1", &*tree.get("a", SeqNo::MAX)?.unwrap());
        assert_eq!(b"e1", &*tree.get("e", SeqNo::MAX)?.unwrap());
    }

    Ok(())
}
