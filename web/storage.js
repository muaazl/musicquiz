/* MusicQuiz Storage Layer
 * Supports:
 *   1) Live server mode (./library.json + ./clips/* + ./covers/*)
 *   2) 100% Offline IndexedDB pack (either synced from server OR imported via streaming ZIP_STORED .zip)
 * Zero dependencies, safe for iPhone Safari (< 5 MB peak RAM during ZIP import).
 */

(function (global) {
  "use strict";

  const DB_NAME = "musicquiz_pack";
  const DB_VERSION = 1;
  const STORE_META = "meta";
  const STORE_FILES = "files";

  function openDb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_META)) db.createObjectStore(STORE_META);
        if (!db.objectStoreNames.contains(STORE_FILES)) db.createObjectStore(STORE_FILES);
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  function idbGet(db, storeName, key) {
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readonly");
      const req = tx.objectStore(storeName).get(key);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  function idbPutBatch(db, storeName, entries) {
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readwrite");
      const store = tx.objectStore(storeName);
      for (const [k, v] of entries) {
        store.put(v, k);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  }

  function idbClearAll(db) {
    return new Promise((resolve, reject) => {
      const tx = db.transaction([STORE_META, STORE_FILES], "readwrite");
      tx.objectStore(STORE_META).clear();
      tx.objectStore(STORE_FILES).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  function guessMime(path) {
    const p = path.toLowerCase();
    if (p.endsWith(".m4a") || p.endsWith(".mp4")) return "audio/mp4";
    if (p.endsWith(".mp3")) return "audio/mpeg";
    if (p.endsWith(".ogg")) return "audio/ogg";
    if (p.endsWith(".wav")) return "audio/wav";
    if (p.endsWith(".jpg") || p.endsWith(".jpeg")) return "image/jpeg";
    if (p.endsWith(".png")) return "image/png";
    if (p.endsWith(".json")) return "application/json";
    return "application/octet-stream";
  }

  /* Streaming ZIP_STORED reader using File.slice() — never loads entire ZIP into RAM */
  async function parseStoredZipDirectory(file) {
    const tailLen = Math.min(file.size, 65557);
    const tailBuf = new Uint8Array(await file.slice(file.size - tailLen, file.size).arrayBuffer());
    const dv = new DataView(tailBuf.buffer, tailBuf.byteOffset, tailBuf.byteLength);

    // Search backwards for End Of Central Directory signature (0x06054b50)
    let eocdPos = -1;
    for (let i = tailBuf.length - 22; i >= 0; i--) {
      if (dv.getUint32(i, true) === 0x06054b50) {
        eocdPos = i;
        break;
      }
    }
    if (eocdPos < 0) {
      throw new Error("Invalid ZIP file: End of Central Directory not found.");
    }

    const totalEntries = dv.getUint16(eocdPos + 10, true);
    const cdSize = dv.getUint32(eocdPos + 12, true);
    const cdOffset = dv.getUint32(eocdPos + 16, true);
    if (cdOffset === 0xffffffff || totalEntries === 0xffff) {
      throw new Error("ZIP64 packs are not supported. Use standard musicquiz-pack.zip.");
    }

    const cdBuf = new Uint8Array(await file.slice(cdOffset, cdOffset + cdSize).arrayBuffer());
    const cdv = new DataView(cdBuf.buffer, cdBuf.byteOffset, cdBuf.byteLength);
    const decoder = new TextDecoder("utf-8");

    const entries = [];
    let pos = 0;
    for (let i = 0; i < totalEntries; i++) {
      if (pos + 46 > cdBuf.length || cdv.getUint32(pos, true) !== 0x02014b50) {
        throw new Error("Corrupted ZIP central directory.");
      }
      const method = cdv.getUint16(pos + 10, true);
      const compSize = cdv.getUint32(pos + 20, true);
      const uncompSize = cdv.getUint32(pos + 24, true);
      const nameLen = cdv.getUint16(pos + 28, true);
      const extraLen = cdv.getUint16(pos + 30, true);
      const commentLen = cdv.getUint16(pos + 32, true);
      const localHeaderOffset = cdv.getUint32(pos + 42, true);
      const name = decoder.decode(cdBuf.subarray(pos + 46, pos + 46 + nameLen));
      pos += 46 + nameLen + extraLen + commentLen;

      if (name.endsWith("/")) continue;
      if (method !== 0) {
        throw new Error(`ZIP entry "${name}" is compressed (method ${method}). Rebuild pack with uncompressed ZIP_STORED (--zip).`);
      }
      entries.push({ name, compSize, uncompSize, localHeaderOffset });
    }
    return entries;
  }

  async function readZipEntryBlob(file, entry) {
    const hdrBuf = new Uint8Array(await file.slice(entry.localHeaderOffset, entry.localHeaderOffset + 30).arrayBuffer());
    const dv = new DataView(hdrBuf.buffer, hdrBuf.byteOffset, hdrBuf.byteLength);
    if (dv.getUint32(0, true) !== 0x04034b50) {
      throw new Error(`Corrupted local header for ${entry.name}`);
    }
    const nameLen = dv.getUint16(26, true);
    const extraLen = dv.getUint16(28, true);
    const dataStart = entry.localHeaderOffset + 30 + nameLen + extraLen;
    return file.slice(dataStart, dataStart + entry.uncompSize, guessMime(entry.name));
  }

  class MusicStorage {
    constructor() {
      this.db = null;
      this.mode = "none"; // "server" | "idb" | "none"
      this.serverAvailable = false;
      this.canServerAnalyze = false;
      this.packZipAvailable = false;
      this.library = null;
      this.coverUrlCache = new Map();
    }

    async ensureDb() {
      if (!this.db) this.db = await openDb();
      return this.db;
    }

    revokeCoverUrls() {
      for (const url of this.coverUrlCache.values()) {
        if (url.startsWith("blob:")) URL.revokeObjectURL(url);
      }
      this.coverUrlCache.clear();
    }

    async init() {
      // Check if local server hosts ./library.json
      try {
        const res = await fetch("./library.json", { cache: "no-cache" });
        if (res.ok) {
          const lib = await res.json();
          if (lib && Array.isArray(lib.tracks) && Array.isArray(lib.clips)) {
            this.serverAvailable = true;
            this.library = lib;
            this.mode = "server";
          }
        }
      } catch (_err) {
        this.serverAvailable = false;
      }

      // Check server analysis API capabilities (only present on local PC server)
      await this.checkServerCapabilities();

      // Check if ./download-pack exists on server (HEAD)
      if (this.serverAvailable) {
        try {
          const head = await fetch("./download-pack", { method: "HEAD" });
          this.packZipAvailable = head.ok;
        } catch (_err) {
          this.packZipAvailable = false;
        }
      }

      // If no server library, load from IndexedDB offline pack
      if (!this.library) {
        try {
          const db = await this.ensureDb();
          const savedLib = await idbGet(db, STORE_META, "library");
          if (savedLib && Array.isArray(savedLib.tracks) && Array.isArray(savedLib.clips)) {
            this.library = savedLib;
            this.mode = "idb";
          }
        } catch (_err) {
          // Ignore IDB unavailable errors
        }
      }
      return {
        mode: this.mode,
        library: this.library,
        serverAvailable: this.serverAvailable,
        canServerAnalyze: this.canServerAnalyze,
        packZipAvailable: this.packZipAvailable,
      };
    }

    async checkServerCapabilities() {
      try {
        const res = await fetch("./api/capabilities", { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          this.canServerAnalyze = Boolean(data && data.canAnalyze);
          return data;
        }
      } catch (_err) {
        // Static hosting or offline shell
      }
      this.canServerAnalyze = false;
      return { canAnalyze: false };
    }

    async reloadServerLibrary() {
      const res = await fetch("./library.json", { cache: "no-cache" });
      if (!res.ok) throw new Error("Server library.json is not ready yet.");
      const lib = await res.json();
      this.revokeCoverUrls();
      this.library = lib;
      this.serverAvailable = true;
      this.mode = "server";
      return lib;
    }

    async saveBrowserAnalyzedPack(library, fileEntries, onProgress) {
      const db = await this.ensureDb();
      await idbClearAll(db);
      this.revokeCoverUrls();

      const total = fileEntries.length;
      let done = 0;
      let batch = [];
      for (const entry of fileEntries) {
        batch.push(entry);
        done += 1;
        if (batch.length >= 10) {
          await idbPutBatch(db, STORE_FILES, batch);
          batch = [];
        }
        if (onProgress) onProgress(done, total, `Saving ${entry[0]}…`);
      }
      if (batch.length > 0) {
        await idbPutBatch(db, STORE_FILES, batch);
      }
      await idbPutBatch(db, STORE_META, [
        ["library", library],
        ["importedAt", new Date().toISOString()],
        ["source", "browser-dsp"],
      ]);

      this.library = library;
      this.mode = "idb";
      return library;
    }

    async hasOfflinePack() {
      try {
        const db = await this.ensureDb();
        const saved = await idbGet(db, STORE_META, "library");
        return Boolean(saved && Array.isArray(saved.tracks));
      } catch (_err) {
        return false;
      }
    }

    async getCoverUrl(relPath) {
      if (!relPath) return "";
      if (this.coverUrlCache.has(relPath)) return this.coverUrlCache.get(relPath);
      if (this.mode === "server") {
        const url = `./${relPath}`;
        this.coverUrlCache.set(relPath, url);
        return url;
      }
      const db = await this.ensureDb();
      const blob = await idbGet(db, STORE_FILES, relPath);
      if (!blob) return "";
      const url = URL.createObjectURL(blob);
      this.coverUrlCache.set(relPath, url);
      return url;
    }

    async loadAudioArrayBuffer(relPath) {
      if (this.mode === "server") {
        const res = await fetch(`./${relPath}`);
        if (!res.ok) throw new Error(`Failed to fetch audio: ${relPath}`);
        return await res.arrayBuffer();
      }
      const db = await this.ensureDb();
      const blob = await idbGet(db, STORE_FILES, relPath);
      if (!blob) throw new Error(`Missing offline audio clip: ${relPath}`);
      return await blob.arrayBuffer();
    }

    async importZipPack(file, onProgress) {
      const db = await this.ensureDb();
      const entries = await parseStoredZipDirectory(file);
      const libEntry = entries.find((e) => e.name === "library.json");
      if (!libEntry) {
        throw new Error("This ZIP does not contain library.json.");
      }

      const libBlob = await readZipEntryBlob(file, libEntry);
      const library = JSON.parse(await libBlob.text());
      if (!library || !Array.isArray(library.tracks) || !Array.isArray(library.clips)) {
        throw new Error("Invalid library.json inside ZIP pack.");
      }

      await idbClearAll(db);
      this.revokeCoverUrls();

      const total = entries.length;
      let done = 0;
      let batch = [];

      for (const entry of entries) {
        if (entry.name === "library.json") {
          done += 1;
          continue;
        }
        const blob = await readZipEntryBlob(file, entry);
        batch.push([entry.name, blob]);
        done += 1;

        if (batch.length >= 12) {
          await idbPutBatch(db, STORE_FILES, batch);
          batch = [];
        }
        if (onProgress) onProgress(done, total, entry.name);
      }

      if (batch.length > 0) {
        await idbPutBatch(db, STORE_FILES, batch);
      }
      await idbPutBatch(db, STORE_META, [
        ["library", library],
        ["importedAt", new Date().toISOString()],
        ["source", "zip"],
      ]);

      this.library = library;
      this.mode = "idb";
      if (onProgress) onProgress(total, total, "Done");
      return library;
    }

    async syncFromServer(onProgress) {
      if (!this.serverAvailable || !this.library) {
        throw new Error("No local server pack available to save.");
      }
      const db = await this.ensureDb();
      await idbClearAll(db);
      this.revokeCoverUrls();

      const lib = this.library;
      const paths = [];
      const seen = new Set();
      for (const tr of lib.tracks) {
        if (tr.cover && !seen.has(tr.cover)) {
          seen.add(tr.cover);
          paths.push(tr.cover);
        }
      }
      for (const cl of lib.clips) {
        if (cl.file && !seen.has(cl.file)) {
          seen.add(cl.file);
          paths.push(cl.file);
        }
      }

      const total = paths.length;
      let done = 0;
      let batch = [];
      for (const rel of paths) {
        const res = await fetch(`./${rel}`);
        if (!res.ok) throw new Error(`Failed downloading ${rel}`);
        const blob = await res.blob();
        batch.push([rel, blob]);
        done += 1;
        if (batch.length >= 10) {
          await idbPutBatch(db, STORE_FILES, batch);
          batch = [];
        }
        if (onProgress) onProgress(done, total, rel);
      }
      if (batch.length > 0) {
        await idbPutBatch(db, STORE_FILES, batch);
      }
      await idbPutBatch(db, STORE_META, [
        ["library", lib],
        ["importedAt", new Date().toISOString()],
        ["source", "server-sync"],
      ]);
      return lib;
    }

    async clearOffline() {
      const db = await this.ensureDb();
      await idbClearAll(db);
      this.revokeCoverUrls();
      if (!this.serverAvailable) {
        this.library = null;
        this.mode = "none";
      }
    }
  }

  global.MusicStorage = MusicStorage;
})(window);
