import { modelArchitectures, type ModelArchitecture } from './model-options';
import type { VoiceTake } from './speech-features';

export interface TrainingTake extends VoiceTake {
  id: string;
  label: string;
}

export interface ModelMatch {
  label: string;
  score: number;
}

export interface ValidationMatches {
  indices: number[];
  matches: Record<ModelArchitecture, ModelMatch[]>;
}

export type RestoredModels = { state: 'missing' | 'stale' | 'unavailable' } |
  { state: 'ready'; exampleKeys: string[]; needsFeatureUpdate: boolean };
export type ModelRequest = { type: 'train'; takes: TrainingTake[] } |
  { type: 'restore'; exampleKeys: string[]; architecture: ModelArchitecture } |
  { type: 'prepare'; architecture: ModelArchitecture } |
  { type: 'match'; takes: VoiceTake[]; architecture: ModelArchitecture } | { type: 'validate'; takes: VoiceTake[] };
export type ModelResult = { type: 'trained'; saved: boolean } | { type: 'restored'; models: RestoredModels } |
  { type: 'prepared' } | { type: 'match'; matches: ModelMatch[] } | ({ type: 'validated' } & ValidationMatches);
export type ModelReply = ModelResult | { type: 'error'; message: string };

export class WordModel {
  private worker?: Worker;
  private queue = Promise.resolve();

  async train(takes: TrainingTake[]): Promise<boolean> {
    const result = await this.request({ type: 'train', takes });
    if (result.type !== 'trained') throw new Error('Unexpected training response.');
    return result.saved;
  }

  async restore(exampleKeys: string[], architecture: ModelArchitecture): Promise<RestoredModels> {
    const result = await this.request({ type: 'restore', exampleKeys, architecture });
    if (result.type !== 'restored') throw new Error('Unexpected saved model response.');
    return result.models;
  }

  async preloadOthers(selected: ModelArchitecture, isCurrent: () => boolean): Promise<void> {
    // Let the page enable recording before posting any background work.
    await new Promise<void>((resolve) => window.setTimeout(resolve, 0));
    for (const architecture of modelArchitectures) {
      if (!isCurrent()) return;
      if (architecture === selected) continue;
      // Queue one model at a time so an incoming match can go ahead of the next preload.
      const result = await this.request({ type: 'prepare', architecture });
      if (result.type !== 'prepared') throw new Error('Unexpected model preload response.');
    }
  }

  async match(takes: VoiceTake[], architecture: ModelArchitecture): Promise<ModelMatch[]> {
    const result = await this.request({ type: 'match', takes, architecture });
    if (result.type !== 'match' || result.matches.length !== takes.length) {
      throw new Error('Unexpected match response.');
    }
    return result.matches;
  }

  async validate(takes: VoiceTake[]): Promise<ValidationMatches> {
    const result = await this.request({ type: 'validate', takes });
    if (result.type !== 'validated' || modelArchitectures.some((key) => result.matches[key].length !== result.indices.length)) {
      throw new Error('Unexpected validation response.');
    }
    return result;
  }

  private request(request: ModelRequest): Promise<ModelResult> {
    // The worker replies in request order. Keep validation from competing with recording or training.
    const task = this.queue.then(() => this.send(request));
    this.queue = task.then(() => {}, () => {});
    return task;
  }

  private send(request: ModelRequest): Promise<ModelResult> {
    const worker = this.worker ??= new Worker(new URL('./word-model-worker.ts', import.meta.url), { type: 'module' });

    return new Promise((resolve, reject) => {
      const listeners = new AbortController();
      const timeout = window.setTimeout(() => fail('The Python worker took too long to respond.'), 90_000);

      function cleanUp(): void {
        window.clearTimeout(timeout);
        listeners.abort();
      }

      const fail = (message: string) => {
        cleanUp();
        worker.terminate();
        this.worker = undefined;
        reject(new Error(message));
      };

      worker.addEventListener('message', (event: MessageEvent<ModelReply>) => {
        if (event.data.type === 'error') {
          if (request.type === 'validate' || request.type === 'prepare') {
            cleanUp();
            reject(new Error(event.data.message));
          } else {
            fail(event.data.message);
          }
        } else {
          cleanUp();
          resolve(event.data);
        }
      }, { signal: listeners.signal });
      worker.addEventListener('error', () => fail('The Python worker could not start.'), { signal: listeners.signal });
      worker.addEventListener('messageerror', () => fail('The Python worker could not read the audio request.'), { signal: listeners.signal });

      try {
        worker.postMessage(request);
      } catch {
        fail('Could not send takes to the Python worker.');
      }
    });
  }
}
