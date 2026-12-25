// Case history lives in this browser's IndexedDB, never on the server.
// Falls back to memory when IndexedDB is unavailable (some private modes).

const DB_NAME = "probstrip";
const STORE = "cases";
let dbPromise = null;
const memory = new Map();

function open() {
  if (!("indexedDB" in window)) return Promise.resolve(null);
  if (!dbPromise) {
    dbPromise = new Promise((resolve) => {
      const request = indexedDB.open(DB_NAME, 1);
      request.onupgradeneeded = () => {
        const store = request.result.createObjectStore(STORE, { keyPath: "case_id" });
        store.createIndex("created_at", "created_at");
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
      request.onblocked = () => resolve(null);
    });
  }
  return dbPromise;
}

function run(mode, action) {
  return open().then((db) => {
    if (!db) return action(null);
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const result = action(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(result instanceof IDBRequest ? result.result : result);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error || new Error("Storage is full. Delete old reports and try again."));
    });
  });
}

export const store = {
  async save(record) {
    await run("readwrite", (s) => (s ? s.put(record) : memory.set(record.case_id, record)));
    return record;
  },
  async get(id) {
    const result = await run("readonly", (s) => (s ? s.get(id) : memory.get(id)));
    return result || null;
  },
  async list() {
    const all = await run("readonly", (s) => (s ? s.getAll() : [...memory.values()]));
    return (all || []).sort((a, b) => (b.created_at || "").localeCompare(a.created_at || ""));
  },
  async update(id, changes) {
    const record = await this.get(id);
    if (!record) throw new Error("This report is no longer stored in this browser.");
    const next = typeof changes === "function" ? changes(structuredClone(record)) : { ...record, ...changes };
    return this.save(next);
  },
  async remove(id) {
    await run("readwrite", (s) => (s ? s.delete(id) : memory.delete(id)));
  },
  async clear() {
    await run("readwrite", (s) => (s ? s.clear() : memory.clear()));
  },
};
