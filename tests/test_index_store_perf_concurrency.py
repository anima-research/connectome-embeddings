import tempfile
import threading
import unittest
import numpy as np
from index_store import IndexRegistry, NamespaceIndex


def unit_vec(seed, dim=4):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


class IndexStoreHardeningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.registry = IndexRegistry(self.temp.name, "test-model", 4)
        self.idx = self.registry.get("hardening/ns", create=True)

    def tearDown(self):
        for idx in self.registry.open.values():
            idx.db.close()
        self.temp.cleanup()

    def test_duplicate_ids_in_single_batch_no_unique_error(self):
        items = [
            {"id": "dup", "text": "first version", "ts": 1.0, "channel": "c1"},
            {"id": "other", "text": "other text", "ts": 2.0, "channel": "c2"},
            {"id": "dup", "text": "second version", "ts": 3.0, "channel": "c3"},
        ]
        to_embed, unchanged = self.idx.plan_upsert(items)
        self.assertEqual(unchanged, [])
        self.assertEqual([it["id"] for it in to_embed], ["dup", "other"])
        vecs = np.stack([unit_vec(10), unit_vec(20)])
        ins, upd = self.idx.commit_vectors(to_embed, vecs)
        self.assertEqual((ins, upd), (2, 0))
        self.assertEqual(self.idx.n, 2)

        # Direct duplicate IDs passed into commit_vectors also deduplicate safely
        v_final = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        ins2, upd2 = self.idx.commit_vectors(
            [
                {"id": "brand-new", "text": "v1", "_sha": self.idx.sha("v1")},
                {"id": "brand-new", "text": "v2", "_sha": self.idx.sha("v2")},
            ],
            np.stack([unit_vec(99), v_final]),
        )
        self.assertEqual((ins2, upd2), (1, 0))
        hits = self.idx.search(v_final, k=1)
        self.assertEqual(hits[0]["id"], "brand-new")
        self.assertEqual(hits[0]["text"], "v2")

    def test_concurrent_duplicate_id_upserts_toctou_safe(self):
        n_threads = 10
        barrier = threading.Barrier(n_threads)
        errors = []

        def worker(tid):
            try:
                items = [
                    {"id": f"shared-{j}", "text": f"thread-{tid}-item-{j}", "ts": float(tid * 10 + j)}
                    for j in range(5)
                ]
                # All threads plan_upsert BEFORE any thread commits (classic TOCTOU window)
                to_embed, _ = self.idx.plan_upsert(items)
                barrier.wait()
                vecs = np.stack([unit_vec(tid * 100 + j) for j in range(len(to_embed))])
                self.idx.commit_vectors(to_embed, vecs)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], f"concurrent upserts raised errors: {errors}")
        self.assertEqual(self.idx.n, 5)
        self.assertEqual(len(self.idx.ids), 5)
        self.assertEqual(len(set(self.idx.ids)), 5)
        db_count = self.idx.db.execute("SELECT count(*) FROM items WHERE deleted=0").fetchone()[0]
        self.assertEqual(db_count, 5)

    def test_search_uses_single_batched_sqlite_query(self):
        items = [
            {"id": f"doc-{i}", "text": f"document body {i}", "ts": float(i), "meta": {"idx": i}}
            for i in range(30)
        ]
        to_embed, _ = self.idx.plan_upsert(items)
        vecs = np.stack([unit_vec(1000 + i) for i in range(30)])
        self.idx.commit_vectors(to_embed, vecs)

        queries = []
        self.idx.db.set_trace_callback(queries.append)
        try:
            hits = self.idx.search(unit_vec(1005), k=25)
        finally:
            self.idx.db.set_trace_callback(None)

        self.assertEqual(len(hits), 25)
        self.assertEqual(hits[0]["id"], "doc-5")
        self.assertEqual(hits[0]["meta"], {"idx": 5})
        selects = [q for q in queries if q.strip().upper().startswith("SELECT")]
        self.assertEqual(len(selects), 1, f"expected 1 batched SELECT query, saw {len(selects)}: {selects}")
        self.assertIn("WHERE id IN (", selects[0])

    def test_exponential_capacity_growth_avoids_per_upsert_copies(self):
        reallocs = 0
        prev_ts_ptr = None
        for i in range(200):
            it = [{"id": f"row-{i}", "text": f"text {i}", "ts": float(i), "level": i % 3, "cursor": float(i)}]
            to_embed, _ = self.idx.plan_upsert(it)
            self.idx.commit_vectors(to_embed, np.stack([unit_vec(2000 + i)]))
            self.assertEqual(self.idx.ts.shape[0], self.idx.M.shape[0])
            self.assertEqual(self.idx.level.shape[0], self.idx.M.shape[0])
            self.assertEqual(self.idx.alive.shape[0], self.idx.M.shape[0])
            self.assertEqual(self.idx.cursor.shape[0], self.idx.M.shape[0])
            cur_ptr = self.idx.ts.ctypes.data
            if prev_ts_ptr is not None and cur_ptr != prev_ts_ptr:
                reallocs += 1
            prev_ts_ptr = cur_ptr
        # With exponential growth over 200 single-row appends, reallocations are O(log N) (<= 15), never 199
        self.assertLess(reallocs, 20, f"expected logarithmic reallocations, observed {reallocs}")
        self.assertEqual(self.idx.n, 200)

    def test_compact_reclaims_tombstones_and_preserves_search(self):
        # Disable auto-compact to test explicit compact() first
        self.idx.compact_ratio = None
        items = [
            {"id": f"k-{i}", "text": f"payload {i}", "ts": float(i), "channel": f"ch-{i % 4}", "kind": "msg"}
            for i in range(50)
        ]
        to_embed, _ = self.idx.plan_upsert(items)
        vecs = np.stack([unit_vec(3000 + i) for i in range(50)])
        self.idx.commit_vectors(to_embed, vecs)

        dead_ids = [f"k-{i}" for i in range(0, 50, 2)]  # 25 dead, 25 live
        self.assertEqual(self.idx.delete(dead_ids), 25)
        self.assertEqual(self.idx.n, 50)

        q = unit_vec(3007)
        before_hits = self.idx.search(q, k=25)
        reclaimed = self.idx.compact()
        self.assertEqual(reclaimed, 25)
        self.assertEqual(self.idx.n, 25)
        self.assertEqual(self.idx.M.shape[0], 25)
        self.assertEqual(len(self.idx.ids), 25)
        self.assertEqual(len(self.idx.row_of), 25)
        db_total = self.idx.db.execute("SELECT count(*) FROM items").fetchone()[0]
        self.assertEqual(db_total, 25)

        after_hits = self.idx.search(q, k=25)
        self.assertEqual(before_hits, after_hits)

        # Re-inserting a previously compacted ID works cleanly
        q_new = unit_vec(9999)
        reinsert = [{"id": "k-0", "text": "resurrected", "ts": 999.0}]
        to_embed2, _ = self.idx.plan_upsert(reinsert)
        self.assertEqual(self.idx.commit_vectors(to_embed2, np.stack([q_new])), (1, 0))
        self.assertEqual(self.idx.search(q_new, k=1)[0]["id"], "k-0")

    def test_auto_compact_threshold_on_delete(self):
        ns = NamespaceIndex(self.idx.path + ".auto", "auto/ns", "test-model", 4, compact_ratio=0.5, compact_min_dead=10)
        try:
            items = [{"id": f"a-{i}", "text": f"v-{i}"} for i in range(20)]
            to_embed, _ = ns.plan_upsert(items)
            ns.commit_vectors(to_embed, np.stack([unit_vec(4000 + i) for i in range(20)]))
            # Delete 10 of 20 (50% >= 0.5 and 10 >= 10) -> auto-compacts immediately
            self.assertEqual(ns.delete([f"a-{i}" for i in range(10)]), 10)
            self.assertEqual(ns.n, 10)
            self.assertEqual(ns.stats()["rows"], 10)
            self.assertEqual(ns.stats()["count"], 10)
        finally:
            ns.db.close()


if __name__ == "__main__":
    unittest.main()
