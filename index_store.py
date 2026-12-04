"""Per-namespace vector index for embed-service.

SQLite is the source of truth (one file per namespace under --index-dir): id, text, sha, ts, channel,
kind, level, meta(JSON), vec(BLOB f16), deleted. An in-memory f32 matrix + parallel metadata arrays are
rebuilt lazily from SQLite on first use and appended on upsert, so search is one matmul over normalised
vectors (cosine) followed by a boolean filter mask and a top-k. Brute force: 100k x 1024 f32 is ~0.4 GB
and a few ms per query on this box; shard/ANN only if a namespace outgrows that.
"""
import hashlib, json, os, re, sqlite3, threading, time
import numpy as np

SAFE = re.compile(r"[^A-Za-z0-9._@:-]")

def ns_file(index_dir, ns):
    return os.path.join(index_dir, SAFE.sub("_", ns) + ".sqlite")

class NamespaceIndex:
    def __init__(self, path, ns, model_id, dim, compact_ratio=0.5, compact_min_dead=64):
        self.path, self.ns, self.model_id, self.dim = path, ns, model_id, dim
        self.compact_ratio = compact_ratio
        self.compact_min_dead = compact_min_dead
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS items(
            row INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, text TEXT NOT NULL, sha TEXT NOT NULL,
            ts REAL, channel TEXT, kind TEXT, level INTEGER, meta TEXT, vec BLOB NOT NULL, deleted INTEGER DEFAULT 0,
            updated REAL)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS items_ts ON items(ts)")
        if "cursor" not in [r[1] for r in self.db.execute("PRAGMA table_info(items)").fetchall()]:
            self.db.execute("ALTER TABLE items ADD COLUMN cursor REAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS info(k TEXT PRIMARY KEY, v TEXT)")
        cur = self.db.execute("SELECT v FROM info WHERE k='model'").fetchone()
        if cur is None:
            self.db.execute("INSERT INTO info VALUES('model',?),('dim',?),('ns',?)", (model_id, str(dim), ns)); self.db.commit()
        elif cur[0] != model_id:
            raise ValueError(f"namespace {ns} was built with {cur[0]}, service runs {model_id}")
        self._loaded = False

    # ---- in-memory mirror -------------------------------------------------
    def _load(self):
        if self._loaded: return
        rows = self.db.execute("SELECT row,id,ts,channel,kind,level,deleted,vec,cursor FROM items ORDER BY row").fetchall()
        n = len(rows)
        cap = max(n, 1)
        self.ids = [r[1] for r in rows]; self.row_of = {r[1]: i for i, r in enumerate(rows)}
        self.channel = [r[3] for r in rows]; self.kind = [r[4] for r in rows]
        self.ts = np.full(cap, np.nan, dtype=np.float64)
        self.level = np.full(cap, -1, dtype=np.int32)
        self.alive = np.zeros(cap, dtype=bool)
        self.cursor = np.full(cap, np.nan, dtype=np.float64)
        self.M = np.zeros((cap, self.dim), dtype=np.float32)
        if n:
            self.ts[:n] = [r[2] if r[2] is not None else np.nan for r in rows]
            self.level[:n] = [r[5] if r[5] is not None else -1 for r in rows]
            self.alive[:n] = [not r[6] for r in rows]
            self.cursor[:n] = [r[8] if r[8] is not None else np.nan for r in rows]
            self.M[:n] = np.frombuffer(b"".join(r[7] for r in rows), dtype=np.float16).reshape(n, self.dim).astype(np.float32)
        self.n = n; self._loaded = True

    def _grow(self, k):
        need = self.n + k
        cap = self.M.shape[0]
        if need <= cap:
            return
        new_cap = max(need, max(cap * 2, 16) if cap < 16 else int(cap * 1.5))
        newM = np.zeros((new_cap, self.dim), dtype=np.float32)
        newM[:self.n] = self.M[:self.n]; self.M = newM
        new_ts = np.full(new_cap, np.nan, dtype=np.float64)
        new_ts[:self.n] = self.ts[:self.n]; self.ts = new_ts
        new_level = np.full(new_cap, -1, dtype=np.int32)
        new_level[:self.n] = self.level[:self.n]; self.level = new_level
        new_alive = np.zeros(new_cap, dtype=bool)
        new_alive[:self.n] = self.alive[:self.n]; self.alive = new_alive
        new_cursor = np.full(new_cap, np.nan, dtype=np.float64)
        new_cursor[:self.n] = self.cursor[:self.n]; self.cursor = new_cursor

    # ---- API ---------------------------------------------------------------
    @staticmethod
    def sha(text): return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def plan_upsert(self, items):
        """Return (to_embed, unchanged) — which items need a fresh vector."""
        with self.lock:
            self._load()
            # Deduplicate duplicate IDs within the same batch (last write wins).
            dedup = {}
            for it in items:
                dedup[it["id"]] = it
            to_embed, unchanged = [], []
            for it in dedup.values():
                s = self.sha(it["text"])
                r = self.db.execute("SELECT sha, deleted FROM items WHERE id=?", (it["id"],)).fetchone()
                if r and r[0] == s and not r[1]:
                    # metadata-only refresh
                    self._update_meta(it); unchanged.append(it["id"])
                else:
                    it["_sha"] = s; to_embed.append(it)
            self.db.commit()
            return to_embed, unchanged

    def _update_meta(self, it):
        self.db.execute("UPDATE items SET ts=?, channel=?, kind=?, level=?, meta=?, cursor=?, updated=? WHERE id=?",
            (it.get("ts"), it.get("channel"), it.get("kind"), it.get("level"), json.dumps(it.get("meta") or {}), it.get("cursor"), time.time(), it["id"]))
        i = self.row_of.get(it["id"])
        if i is not None:
            self.ts[i] = it.get("ts") if it.get("ts") is not None else np.nan
            self.channel[i] = it.get("channel"); self.kind[i] = it.get("kind")
            self.level[i] = it.get("level") if it.get("level") is not None else -1
            self.cursor[i] = it.get("cursor") if it.get("cursor") is not None else np.nan

    def commit_vectors(self, items, vecs):
        """items: the to_embed list from plan_upsert, vecs: (len(items), dim) normalised f32."""
        with self.lock:
            self._load()
            now = time.time()
            # Last-write-wins deduplication within the commit batch avoids duplicate
            # INSERTs even when callers submit duplicate IDs or race across plan/commit.
            batch = {}
            for it, v in zip(items, vecs):
                batch[it["id"]] = (it, v)
            new_rows = []
            updated_count = 0
            for item_id, (it, v) in batch.items():
                sha = it.get("_sha") or self.sha(it["text"])
                blob = v.astype(np.float16).tobytes()
                i = self.row_of.get(item_id)
                if i is not None:  # existing row (or inserted concurrently since plan_upsert): overwrite in place
                    self.db.execute(
                        """INSERT INTO items(id,text,sha,ts,channel,kind,level,meta,vec,cursor,deleted,updated)
                           VALUES(?,?,?,?,?,?,?,?,?,?,0,?)
                           ON CONFLICT(id) DO UPDATE SET
                             text=excluded.text, sha=excluded.sha, ts=excluded.ts, channel=excluded.channel,
                             kind=excluded.kind, level=excluded.level, meta=excluded.meta, vec=excluded.vec,
                             cursor=excluded.cursor, deleted=0, updated=excluded.updated""",
                        (item_id, it["text"], sha, it.get("ts"), it.get("channel"), it.get("kind"), it.get("level"),
                         json.dumps(it.get("meta") or {}), blob, it.get("cursor"), now))
                    self.cursor[i] = it.get("cursor") if it.get("cursor") is not None else np.nan
                    self.M[i] = v; self.alive[i] = True
                    self.ts[i] = it.get("ts") if it.get("ts") is not None else np.nan
                    self.channel[i] = it.get("channel"); self.kind[i] = it.get("kind")
                    self.level[i] = it.get("level") if it.get("level") is not None else -1
                    updated_count += 1
                else:
                    self.db.execute(
                        """INSERT INTO items(id,text,sha,ts,channel,kind,level,meta,vec,cursor,deleted,updated)
                           VALUES(?,?,?,?,?,?,?,?,?,?,0,?)
                           ON CONFLICT(id) DO UPDATE SET
                             text=excluded.text, sha=excluded.sha, ts=excluded.ts, channel=excluded.channel,
                             kind=excluded.kind, level=excluded.level, meta=excluded.meta, vec=excluded.vec,
                             cursor=excluded.cursor, deleted=0, updated=excluded.updated""",
                        (item_id, it["text"], sha, it.get("ts"), it.get("channel"), it.get("kind"), it.get("level"),
                         json.dumps(it.get("meta") or {}), blob, it.get("cursor"), now))
                    new_rows.append((it, v))
            if new_rows:
                k = len(new_rows)
                self._grow(k)
                start, end = self.n, self.n + k
                self.M[start:end] = np.stack([v for _, v in new_rows])
                self.ts[start:end] = [it.get("ts") if it.get("ts") is not None else np.nan for it, _ in new_rows]
                self.level[start:end] = [it.get("level") if it.get("level") is not None else -1 for it, _ in new_rows]
                self.alive[start:end] = True
                self.cursor[start:end] = [it.get("cursor") if it.get("cursor") is not None else np.nan for it, _ in new_rows]
                for it, _ in new_rows:
                    self.row_of[it["id"]] = self.n
                    self.ids.append(it["id"])
                    self.channel.append(it.get("channel"))
                    self.kind.append(it.get("kind"))
                    self.n += 1
            self.db.commit()
            return len(new_rows), updated_count

    def delete(self, ids, compact=False):
        with self.lock:
            self._load(); n = 0
            for i_ in ids:
                i = self.row_of.get(i_)
                if i is not None and self.alive[i]:
                    self.alive[i] = False; n += 1
                    self.db.execute("UPDATE items SET deleted=1, updated=? WHERE id=?", (time.time(), i_))
            self.db.commit()
            if n and (compact or self._should_compact()):
                self.compact()
            return n

    def _should_compact(self):
        if self.compact_ratio is None or self.n == 0:
            return False
        dead = self.n - int(self.alive[:self.n].sum())
        return dead >= self.compact_min_dead and (dead / self.n) >= self.compact_ratio

    def compact(self, vacuum=False):
        """Reclaim tombstoned rows from in-memory arrays and SQLite without changing live search results."""
        with self.lock:
            self._load()
            live_idx = np.flatnonzero(self.alive[:self.n])
            reclaimed = self.n - len(live_idx)
            if reclaimed > 0:
                new_n = len(live_idx)
                cap = max(new_n, 1)
                newM = np.zeros((cap, self.dim), dtype=np.float32)
                new_ts = np.full(cap, np.nan, dtype=np.float64)
                new_level = np.full(cap, -1, dtype=np.int32)
                new_alive = np.zeros(cap, dtype=bool)
                new_cursor = np.full(cap, np.nan, dtype=np.float64)
                if new_n:
                    newM[:new_n] = self.M[live_idx]
                    new_ts[:new_n] = self.ts[live_idx]
                    new_level[:new_n] = self.level[live_idx]
                    new_alive[:new_n] = True
                    new_cursor[:new_n] = self.cursor[live_idx]
                self.M = newM
                self.ts = new_ts
                self.level = new_level
                self.alive = new_alive
                self.cursor = new_cursor
                self.ids = [self.ids[i] for i in live_idx]
                self.channel = [self.channel[i] for i in live_idx]
                self.kind = [self.kind[i] for i in live_idx]
                self.row_of = {id_: idx for idx, id_ in enumerate(self.ids)}
                self.n = new_n
            self.db.execute("DELETE FROM items WHERE deleted=1")
            self.db.commit()
            if vacuum:
                self.db.execute("VACUUM")
            return reclaimed

    def search(self, qvec, k=10, ts_from=None, ts_to=None, channel=None, kinds=None, level=None, min_score=None, with_text=True, snippet=400):
        with self.lock:
            self._load()
            if self.n == 0: return []
            mask = self.alive[:self.n].copy()
            if ts_from is not None: mask &= (self.ts[:self.n] >= ts_from)
            if ts_to is not None: mask &= (self.ts[:self.n] <= ts_to)
            if channel is not None: mask &= np.array([c == channel for c in self.channel[:self.n]], dtype=bool)
            if kinds: mask &= np.array([kd in kinds for kd in self.kind[:self.n]], dtype=bool)
            if level is not None: mask &= (self.level[:self.n] == level)
            if not mask.any(): return []
            scores = self.M[:self.n] @ qvec.astype(np.float32)
            scores = np.where(mask, scores, -np.inf)
            k = min(k, int(mask.sum()))
            top = np.argpartition(-scores, k - 1)[:k]; top = top[np.argsort(-scores[top])]
            kept = [int(i) for i in top if np.isfinite(scores[i]) and (min_score is None or scores[i] >= min_score)]
            if not kept: return []
            kept_ids = [self.ids[i] for i in kept]
            rows_by_id = {}
            for off in range(0, len(kept_ids), 900):
                chunk = kept_ids[off:off + 900]
                placeholders = ",".join("?" for _ in chunk)
                for row_id, text_val, meta_val in self.db.execute(
                    f"SELECT id, text, meta FROM items WHERE id IN ({placeholders})", chunk
                ).fetchall():
                    rows_by_id[row_id] = (text_val, meta_val)
            out = []
            for i in kept:
                item_id = self.ids[i]
                r = rows_by_id.get(item_id)
                text = r[0] if r else ""
                hit = {"id": item_id, "score": round(float(scores[i]), 4), "ts": None if np.isnan(self.ts[i]) else float(self.ts[i]),
                       "channel": self.channel[i], "kind": self.kind[i], "level": int(self.level[i]) if self.level[i] >= 0 else None,
                       "meta": json.loads(r[1]) if r and r[1] else {}}
                if with_text: hit["text"] = text if snippet is None or len(text) <= snippet else text[:snippet] + "…"
                hit["chars"] = len(text)
                out.append(hit)
            return out

    def stats(self):
        with self.lock:
            self._load()
            alive = self.alive[:self.n]
            by_kind = {}
            for kd, a, t, c in zip(self.kind[:self.n], alive, self.ts[:self.n], self.cursor[:self.n]):
                if not a: continue
                d = by_kind.setdefault(kd or "?", {"count": 0, "max_ts": None, "min_ts": None, "max_cursor": None})
                d["count"] += 1
                if not np.isnan(c): d["max_cursor"] = c if d["max_cursor"] is None else max(d["max_cursor"], c)
                if not np.isnan(t):
                    d["max_ts"] = t if d["max_ts"] is None else max(d["max_ts"], t)
                    d["min_ts"] = t if d["min_ts"] is None else min(d["min_ts"], t)
            return {"namespace": self.ns, "model": self.model_id, "dim": self.dim, "count": int(alive.sum()),
                    "rows": self.n, "by_kind": by_kind, "file_bytes": os.path.getsize(self.path)}

class IndexRegistry:
    def __init__(self, index_dir, model_id, dim):
        os.makedirs(index_dir, exist_ok=True)
        self.dir, self.model_id, self.dim = index_dir, model_id, dim
        self.lock = threading.Lock(); self.open = {}

    def get(self, ns, create=False):
        if not ns or len(ns) > 200 or ns.startswith("."): raise ValueError("bad namespace")
        with self.lock:
            if ns in self.open: return self.open[ns]
            path = ns_file(self.dir, ns)
            if not os.path.exists(path) and not create: return None
            idx = NamespaceIndex(path, ns, self.model_id, self.dim); self.open[ns] = idx; return idx

    def list(self):
        with self.lock:
            out = []
            for f in sorted(os.listdir(self.dir)):
                if f.endswith(".sqlite"):
                    p = os.path.join(self.dir, f)
                    try:
                        c = sqlite3.connect(p); r = c.execute("SELECT v FROM info WHERE k='ns'").fetchone(); n = c.execute("SELECT count(*) FROM items WHERE deleted=0").fetchone()[0]; c.close()
                    except Exception: r, n = None, None
                    ns = r[0] if r else f[:-7]
                    out.append({"namespace": ns, "count": n, "file_bytes": os.path.getsize(p), "open": ns in self.open})
            return out
