import { normalizeVolume, normalizedAudioFolder, volumeNormalization } from './audio-normalization';
import { createMicHighPass, micAudioFilter } from './mic-high-pass';
import type { VoiceTake } from './speech-features';
import { decodeArchiveWav, encodeWav } from './wav';
import type { WordPrediction } from './word-prediction';

export interface WordLabel {
  word: string;
  laneId: string;
}

type Source = 'teach' | 'test' | 'rhythm-clip' | 'rhythm-take';

interface RecordDetails {
  source: Source;
  groupId: string;
  label?: WordLabel;
  prediction?: WordPrediction;
  model?: string;
  choices?: WordLabel[];
  discarded?: boolean;
  onsetSeconds?: number;
  timingSeconds?: number;
  startSeconds?: number;
  endSeconds?: number;
  step?: number;
  stepsPerBeat?: number;
  tempo?: number;
  bars?: number;
  leadSamples?: number;
  tailSamples?: number;
  recordingOffsetMs?: number;
  partial?: boolean;
}

interface RecordMetadata extends RecordDetails {
  version: 1;
  id: string;
  file: string;
  capturedAt: string;
  sampleRate: number;
  durationSeconds: number;
  audioFilter?: typeof micAudioFilter;
  audioNormalization?: typeof volumeNormalization;
}

export interface DatasetEntry {
  metadata: RecordMetadata;
  wav: Blob;
  filePending: boolean;
}

export const otherSound: WordLabel = { word: 'Other sound', laneId: 'other' };
const storeName = 'recordings';

async function normalizedEntry(entry: DatasetEntry): Promise<DatasetEntry> {
  if (entry.metadata.audioNormalization === volumeNormalization) return entry;
  const take = decodeArchiveWav(await entry.wav.arrayBuffer());
  if (entry.metadata.audioFilter !== micAudioFilter) createMicHighPass(take.sampleRate)(take.samples);
  normalizeVolume(take.samples);
  const metadata: RecordMetadata = {
    ...entry.metadata, file: `${normalizedAudioFolder}/${entry.metadata.id}.wav`,
    audioFilter: micAudioFilter, audioNormalization: volumeNormalization,
  };
  return { ...entry, metadata, wav: encodeWav(take) };
}

function openArchive(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('boom-boom-dataset', 1);
    request.onupgradeneeded = () => request.result.createObjectStore(storeName, { keyPath: 'metadata.id' });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function saveInBrowser(database: Promise<IDBDatabase>, entry: DatasetEntry): Promise<void> {
  const db = await database;
  await new Promise<void>((resolve, reject) => {
    const transaction = db.transaction(storeName, 'readwrite');
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction.error);
    transaction.objectStore(storeName).put(entry);
  });
}

async function listEntries(database: Promise<IDBDatabase>): Promise<DatasetEntry[]> {
  const db = await database;
  return new Promise((resolve, reject) => {
    const request = db.transaction(storeName).objectStore(storeName).getAll();
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export class Dataset {
  private readonly database = openArchive();
  private readonly records = new Map<string, DatasetEntry>();
  private readonly writes = new Map<string, Promise<void>>();
  private readonly fileErrors = new Set<string>();
  private readonly storageErrors = new Set<string>();
  private readonly listeners = new Set<() => void>();
  private archiveUnavailable = false;
  readonly ready: Promise<void>;

  constructor() {
    this.ready = this.restore();
  }

  private async restore(): Promise<void> {
    try {
      for (const saved of await listEntries(this.database)) {
        const entry = await normalizedEntry(saved).catch(() => saved);
        if (this.records.has(entry.metadata.id)) continue;
        this.records.set(entry.metadata.id, entry);
        if (import.meta.env.DEV && entry.filePending) this.persist(entry);
        else if (entry !== saved) await saveInBrowser(this.database, entry).catch(() => {});
      }
    } catch {
      this.archiveUnavailable = true;
    }
    if (import.meta.env.DEV) await this.restoreTrainingFiles();
    this.notify();
  }

  private async restoreTrainingFiles(): Promise<void> {
    try {
      const response = await fetch('/__boom-dataset/training', { method: 'POST', signal: AbortSignal.timeout(8_000) });
      if (!response.ok) return;
      const files: { metadata: RecordMetadata; wav: string }[] = await response.json();
      for (const { metadata, wav } of files) {
        const local = this.records.get(metadata.id);
        if (local?.filePending) continue;
        const bytes = Uint8Array.from(atob(wav), (byte) => byte.charCodeAt(0));
        const entry = { metadata, wav: new Blob([bytes], { type: 'audio/wav' }), filePending: false };
        this.records.set(metadata.id, await normalizedEntry(entry).catch(() => entry));
      }
    } catch {
      // The browser archive remains usable if the local file endpoint is unavailable.
    }
  }

  get entries(): DatasetEntry[] { return [...this.records.values()]; }

  get status(): string {
    const count = this.records.size - this.storageErrors.size;
    const total = `${count} saved ${count === 1 ? 'recording' : 'recordings'}.`;
    if (this.storageErrors.size) return `${total} Some recordings still need saving.`;
    if (this.fileErrors.size) return `${total} Some file copies are pending. Recordings are in this browser.`;
    if (this.archiveUnavailable && !import.meta.env.DEV) return 'Browser storage is unavailable.';
    if (this.writes.size) return `Saving ${count} ${count === 1 ? 'recording' : 'recordings'}…`;
    return `${total} ${import.meta.env.DEV ? 'WAV and labels are in the local dataset folder.' : 'Recordings are stored in this browser.'}`;
  }

  subscribe(listener: () => void): void { this.listeners.add(listener); }

  add(take: VoiceTake, details: RecordDetails, id: string = crypto.randomUUID()): DatasetEntry {
    const metadata: RecordMetadata = {
      ...details,
      version: 1,
      id,
      file: `${normalizedAudioFolder}/${id}.wav`,
      audioFilter: micAudioFilter,
      audioNormalization: volumeNormalization,
      capturedAt: new Date().toISOString(),
      sampleRate: take.sampleRate,
      durationSeconds: take.samples.length / take.sampleRate,
    };
    const entry = { metadata, wav: encodeWav(take), filePending: import.meta.env.DEV };
    this.records.set(id, entry);
    this.persist(entry);
    return entry;
  }

  update(entry: DatasetEntry, changes: Partial<RecordDetails>): void {
    entry.metadata = { ...entry.metadata, ...changes };
    entry.filePending = import.meta.env.DEV;
    this.persist(entry);
  }

  private persist(entry: DatasetEntry): void {
    const snapshot = { ...entry };
    const id = snapshot.metadata.id;
    const task = (this.writes.get(id) ?? Promise.resolve()).then(async () => {
      let browserSaved = await saveInBrowser(this.database, snapshot).then(() => true, () => false);

      if (import.meta.env.DEV) {
        try {
          const response = await fetch('/__boom-dataset', {
            method: 'PUT',
            headers: { 'Content-Type': 'audio/wav', 'X-Boom-Record': encodeURIComponent(JSON.stringify(snapshot.metadata)) },
            body: snapshot.wav,
            signal: AbortSignal.timeout(10_000),
          });
          if (!response.ok) throw new Error('Could not write dataset files.');
          this.fileErrors.delete(id);
          if (snapshot.metadata === entry.metadata) entry.filePending = false;
          if (browserSaved) await saveInBrowser(this.database, { ...snapshot, filePending: false }).catch(() => {});
          browserSaved = true; // The disk copy is durable even if browser storage is full.
        } catch {
          this.fileErrors.add(id);
        }
      }

      if (browserSaved) this.storageErrors.delete(id);
      else this.storageErrors.add(id);
    });
    this.writes.set(id, task);
    this.notify();
    void task.then(() => {
      if (this.writes.get(id) === task) this.writes.delete(id);
      this.notify();
    });
  }

  private notify(): void { for (const listener of this.listeners) listener(); }
}
