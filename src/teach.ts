import { normalizeVolume } from './audio-normalization';
import { drumLanes, type DrumLane } from './drums';
import type { Dataset, DatasetEntry, WordLabel } from './dataset';
import { Microphone, microphoneError } from './microphone';
import { modelArchitectures, modelOptions, savedModel, saveModel, starterModelOptions, type ModelArchitecture } from './model-options';
import { reviewedWord, setupModelValidation, type ValidationState } from './model-validation';
import { setupRangeDial } from './range-dial';
import { isTrainingReview, recordingGroup, trainingExampleKey } from './review-split';
import type { VoiceTake } from './speech-features';
import type { StarterModel } from './starter-model';
import { decodeArchiveWav } from './wav';
import { WordDetector } from './word-detector';
import { WordModel, type TrainingTake } from './word-model';
import { withPapThreshold, wordPrediction, type WordPrediction } from './word-prediction';

const minimumTakes = 10;

interface WordCard {
  laneId: string;
  drum: string;
  word: string;
  record: HTMLButtonElement;
  progress: HTMLProgressElement;
  count: HTMLSpanElement;
  review: HTMLDetailsElement;
  list: HTMLOListElement;
  takes: (VoiceTake & { archived: DatasetEntry })[];
}

type ReviewedExample = Pick<TrainingTake, 'id' | 'label'> & { wav: Blob };

type Capture = { kind: 'teach'; card: WordCard; word: string } | { kind: 'test' };

type Session = Capture & {
  groupId: string;
  mic: Microphone;
  detector: WordDetector;
  timer?: number;
};

type ModelState = 'untrained' | 'stale' | 'restoring' | 'training' | 'ready' | 'matching';

export function setupTeach(
  enableAudio: () => Promise<AudioContext>,
  onRecordingChange: (recording: boolean) => void,
  onAvailabilityChange: () => void,
  onPreview: () => void,
  dataset: Dataset,
  review: {
    showTest: (entry: DatasetEntry, prediction?: WordPrediction) => void;
    showValidation: (state: ValidationState) => void;
  },
  onModelChange: () => Promise<void> | undefined,
  onPapThresholdChange: (threshold: number) => void,
  noiseFloorScale: () => number,
) {
  const words = document.querySelector<HTMLDivElement>('#teach-words')!;
  const status = document.querySelector<HTMLParagraphElement>('#teach-status')!;
  const modelStatus = document.querySelector<HTMLParagraphElement>('#model-status')!;
  const modelSelect = document.querySelector<HTMLSelectElement>('#model-architecture')!;
  const trainButton = document.querySelector<HTMLButtonElement>('#train-model')!;
  const testButton = document.querySelector<HTMLButtonElement>('#test-model')!;
  const cards = drumLanes.map(createCard);
  const model = new WordModel();
  const validation = setupModelValidation(dataset, model, review.showValidation);
  let architecture = savedModel();
  let starter: StarterModel | undefined;
  let modelState: ModelState = 'untrained';
  let modelGeneration = 0;
  let loadingExamples = true;
  let newExamples = false;
  let modelsSaved = false;
  let reviewedExamples: ReviewedExample[] = [];
  let reviewedSignature = '';
  let fittedSignature = '';
  let trainedSummary = '';
  let active: Session | undefined;
  let rhythmBusy = false;
  let preview: AudioBufferSourceNode | undefined;
  let previewRequest = 0;
  let lastTest: DatasetEntry | undefined;
  const papDial = setupRangeDial('pap-threshold', 'boom-boom-pap-threshold', (value) => `${value}%`, () => {
    if (architecture !== 'rf' || modelState !== 'ready' || active || rhythmBusy) return;
    const threshold = papThreshold();
    const prediction = lastTest?.metadata.prediction;
    if (lastTest && prediction?.score?.kind === 'pap') {
      const updated = withPapThreshold(prediction, threshold);
      review.showTest(lastTest, updated);
      showTestMatch(updated);
    }
    onPapThresholdChange(threshold);
    validation.setThreshold(threshold);
  });
  const papThreshold = () => papDial.value() / 100;
  validation.setThreshold(papThreshold());

  for (const [value, { name }] of Object.entries(modelOptions)) modelSelect.add(new Option(name, value));
  modelSelect.value = architecture;
  modelSelect.addEventListener('change', async () => {
    if (modelSelect.disabled) return;
    const selected = modelSelect.value as ModelArchitecture;
    const restoreFocus = document.activeElement === modelSelect;
    if (starter && selected !== architecture) {
      modelState = 'restoring';
      updateControls();
      setStatus(`Loading ${starterModelOptions[selected].name}…`, 'idle', modelStatus);
      try {
        const { loadStarterModel } = await import('./starter-model');
        starter = await loadStarterModel(selected);
      } catch (error) {
        console.error('Could not switch starter model', error);
        modelSelect.value = architecture;
        setStatus(`Could not load ${starterModelOptions[selected].name}. ${starterModelOptions[architecture].name} is still ready.`, 'error', modelStatus);
        return;
      } finally {
        modelState = 'ready';
        updateControls();
        if (restoreFocus && document.activeElement === document.body && !modelSelect.disabled) modelSelect.focus();
      }
    }
    architecture = selected;
    saveModel(architecture);
    updateControls();
    if (modelState !== 'ready') return;
    showReadyModel();
    await onModelChange();
    if (restoreFocus && document.activeElement === document.body && !modelSelect.disabled) modelSelect.focus();
  });

  for (const card of cards) {
    card.record.addEventListener('click', () => {
      if (active?.kind === 'teach' && active.card === card) {
        const count = card.takes.length;
        endSession(count ? `Stopped. ${count} saved for “${active.word}”.` : 'Recording stopped.');
      } else if (!loadingExamples && !active && !rhythmBusy && !modelBusy()) {
        void beginCapture({ kind: 'teach', card, word: card.word });
      }
    });
    card.review.addEventListener('toggle', () => {
      if (card.review.open) renderTakes(card);
      else card.list.replaceChildren();
    });
  }
  trainButton.addEventListener('click', () => void trainModel());
  testButton.addEventListener('click', () => {
    if (active?.kind === 'test') endSession('Test cancelled. Select Test a word to try again.');
    else if (canCaptureRhythm() && !rhythmBusy) void beginCapture({ kind: 'test' });
  });
  window.addEventListener('pagehide', () => {
    if (active) endSession('Recording stopped.');
    stopPreview();
  });

  function createCard(lane: DrumLane): WordCard {
    const element = document.createElement('div');
    element.className = `teach-card track-${lane.id}`;
    element.innerHTML = `
      <span class="lane-name">${lane.name}</span>
      <div class="teach-entry">
        <span class="taught-word">${lane.word}</span>
        <button class="record-button" type="button" aria-describedby="teach-status">Record</button>
      </div>
      <div class="teach-progress">
        <progress value="0" max="${minimumTakes}" aria-label="${lane.name} examples toward the training minimum"></progress>
        <span>0 saved</span>
      </div>
      <details class="teach-review" hidden>
        <summary aria-label="Review takes for ${lane.name}">Review takes</summary>
        <ol></ol>
      </details>`;

    words.append(element);
    return {
      laneId: lane.id,
      drum: lane.name,
      word: lane.word,
      record: element.querySelector('button')!,
      progress: element.querySelector('progress')!,
      count: element.querySelector('.teach-progress span')!,
      review: element.querySelector('details')!,
      list: element.querySelector('ol')!,
      takes: [],
    };
  }

  function setStatus(message: string, state = 'idle', target = status): void {
    target.dataset.state = state;
    target.textContent = message;
  }

  function modelBusy(): boolean {
    return modelState === 'restoring' || modelState === 'training' || modelState === 'matching';
  }

  function canTrain(): boolean {
    return cards.every((card) => card.takes.length >= minimumTakes);
  }

  function showReadyModel(): void {
    if (starter) {
      const instruction = canTrain() ? 'Select Train models to use your own examples.' :
        `Teach ${minimumTakes} examples of each word to train your own model.`;
      setStatus(`${starterModelOptions[architecture].name} ready. ${instruction}`, 'complete', modelStatus);
      return;
    }
    const name = modelOptions[architecture].name;
    const updateReason = fittedSignature ? 'your changed examples' : 'the new audio features';
    const update = newExamples ? ` Select Update models to use ${updateReason}.` : '';
    const storage = modelsSaved ? '' : ' The browser could not save the trained models.';
    setStatus(`${name} ready · ${trainedSummary}.${update}${storage}`, 'complete', modelStatus);
  }

  function invalidateModel(): void {
    if (modelState !== 'ready' || starter) return;
    modelState = 'stale';
    clearValidation();
    setStatus('Your words or takes changed. Train again when your takes are ready.', 'idle', modelStatus);
  }

  function clearValidation(): void {
    modelGeneration += 1;
    validation.setModels();
  }

  function controlsLocked(): boolean {
    return loadingExamples || Boolean(active) || rhythmBusy || modelBusy();
  }

  function updateControls(): void {
    const locked = controlsLocked();
    for (const card of cards) {
      const current = active?.kind === 'teach' && active.card === card;
      const count = card.takes.length;
      card.record.textContent = current ? 'Stop' : 'Record';
      card.record.setAttribute('aria-label', current ? `Stop recording ${card.drum}` : `Record ${card.drum}`);
      card.record.classList.toggle('is-recording', current);
      card.record.disabled = !current && locked;
      card.progress.value = Math.min(count, minimumTakes);
      card.progress.hidden = count >= minimumTakes;
      card.count.textContent = `${count} saved`;
      card.review.hidden = count === 0;
      if (!count) card.review.open = false;
      for (const button of card.list.querySelectorAll('button')) button.disabled = locked;
    }

    const testing = active?.kind === 'test';
    modelSelect.disabled = locked;
    papDial.setLocked(locked || modelState !== 'ready' || architecture !== 'rf');
    trainButton.disabled = locked || (modelState === 'ready' && !starter && !newExamples) || !canTrain();
    if (modelState === 'restoring') trainButton.textContent = 'Loading models…';
    else if (modelState === 'training') trainButton.textContent = 'Training…';
    else trainButton.textContent = (modelState === 'ready' && !starter) || modelState === 'stale' ? 'Update models' : 'Train models';
    testButton.disabled = !testing && (locked || modelState !== 'ready');
    testButton.textContent = testing ? 'Stop test' : modelState === 'matching' ? 'Matching…' : 'Test a word';
    testButton.classList.toggle('is-recording', testing);
    onAvailabilityChange();
  }

  function endSession(message: string, state = 'idle'): void {
    if (!active) return;
    const session = active;
    active = undefined;
    window.clearTimeout(session.timer);
    session.mic.stop();
    onRecordingChange(false);
    updateControls();
    if (session.kind === 'teach' && modelState === 'ready' && newExamples) showReadyModel();
    setStatus(message, state, session.kind === 'test' ? modelStatus : status);
  }

  async function beginCapture(capture: Capture): Promise<void> {
    const session: Session = {
      ...capture,
      groupId: crypto.randomUUID(),
      mic: new Microphone(),
      detector: new WordDetector(undefined, noiseFloorScale()),
    };
    active = session;
    const target = session.kind === 'test' ? modelStatus : status;
    stopPreview();
    onRecordingChange(true);
    updateControls();
    setStatus('Opening the microphone. Allow access if your browser asks.', 'listening', target);

    try {
      await session.mic.start(enableAudio, (frame, sampleRate) => processFrame(session, frame, sampleRate), () => {
        if (active === session) endSession('Microphone input stopped. Reconnect it and try again.', 'error');
      });
      if (active !== session) return;
      setStatus('Stay quiet for a moment while the mic measures the room.', 'listening', target);
      setTimer(session, 5_000, 'No microphone signal yet. Check your input and try again.');
    } catch (error) {
      if (active === session) endSession(microphoneError(error), 'error');
    }
  }

  function setTimer(session: Session, delay: number, message: string): void {
    window.clearTimeout(session.timer);
    session.timer = window.setTimeout(() => {
      if (active === session) endSession(message, 'error');
    }, delay);
  }

  function processFrame(session: Session, frame: Float32Array, sampleRate: number): void {
    if (active !== session) return;
    const result = session.detector.push(frame);
    if (!result) return;
    if (result.kind === 'take') normalizeVolume(result.samples);
    if (session.kind === 'test') {
      if (result.kind === 'take') void matchTake({ samples: result.samples, sampleRate }, session.groupId);
      else if (result.kind === 'ready') {
        setStatus('Say one of your taught words, then pause.', 'listening', modelStatus);
        setTimer(session, 15_000, 'No usable word heard. Select Test a word to try again.');
      } else {
        setStatus('Say one short word, then pause.', 'listening', modelStatus);
      }
      return;
    }
    const { card, word } = session;

    switch (result.kind) {
      case 'ready':
        setStatus(`Say “${word}”, then pause for about half a second before repeating.`, 'listening');
        break;
      case 'short':
        setStatus(`That sound was too short. Say “${word}” again.`, 'listening');
        return;
      case 'long':
        setStatus(`That sound was too long. Pause, then say “${word}” once.`, 'listening');
        return;
      case 'take': {
        const take = { samples: result.samples, sampleRate };
        const archived = dataset.add(take, { source: 'teach', groupId: session.groupId, label: { laneId: card.laneId, word } });
        card.takes.push({ ...take, archived });
        newExamples = true;
        if (card.review.open) renderTakes(card);
        const count = card.takes.length;
        updateControls();
        setStatus(`Take ${count} saved. Pause, then say “${word}” again.`, 'listening');
        break;
      }
    }

    setTimer(session, 45_000, 'Recording paused after 45 seconds without a usable take. Select Record to continue.');
  }

  function syncReviewedExamples(): void {
    const examples = dataset.entries.flatMap(({ metadata, wav }) => {
      if (!isTrainingReview(metadata)) return [];
      const label = reviewedWord(metadata);
      return label ? [{ id: metadata.id, label: label.laneId, wav }] : [];
    });
    const signature = examples.map(trainingExampleKey).sort().join(',');
    if (signature === reviewedSignature) return;
    reviewedExamples = examples;
    reviewedSignature = signature;
    if (loadingExamples) return;
    newExamples = true;
    if (modelState === 'ready') showReadyModel();
    updateControls();
  }

  async function collectTrainingExamples(): Promise<TrainingTake[]> {
    const teachingTakes = cards.flatMap((card) => card.takes.map(({ samples, sampleRate, archived }) => ({
      samples, sampleRate, label: card.laneId, id: archived.metadata.id,
    })));
    const reviewed = await Promise.allSettled(reviewedExamples.map(async ({ id, label, wav }) => ({
      ...decodeArchiveWav(await wav.arrayBuffer()), id, label,
    })));
    return [...teachingTakes, ...reviewed.flatMap((result) => result.status === 'fulfilled' ? [result.value] : [])];
  }

  function trainingSignature(takes: TrainingTake[]): string {
    return takes.map(trainingExampleKey).sort().join(',');
  }

  function setReadyModel(takes: TrainingTake[], saved: boolean, changed: boolean, restored?: { needsFeatureUpdate: boolean }): void {
    starter = undefined;
    const ids = new Set(takes.map(({ id }) => id));
    const fittedEntries = dataset.entries.filter(({ metadata }) => ids.has(metadata.id));
    const reviewedCount = fittedEntries.filter(({ metadata }) => isTrainingReview(metadata)).length;
    const mix = reviewedCount ? ` including ${reviewedCount} reviewed clips` : '';
    const totals = cards.map(({ laneId, word }) =>
      `${takes.filter(({ label }) => label === laneId).length} ${word}`).join(' + ');
    fittedSignature = restored?.needsFeatureUpdate ? '' : trainingSignature(takes);
    trainedSummary = `${totals} examples${mix}`;
    modelsSaved = saved;
    newExamples = changed || Boolean(restored?.needsFeatureUpdate);
    modelState = 'ready';
    showReadyModel();
    const groups = new Set(fittedEntries.map(({ metadata }) => recordingGroup(metadata)));
    const generation = ++modelGeneration;
    if (restored) {
      const isCurrent = () => generation === modelGeneration;
      void model.preloadOthers(architecture, isCurrent)
        .catch((error) => console.warn('Could not preload the other word models', error))
        .then(() => { if (isCurrent()) validation.setModels(groups); });
    } else validation.setModels(groups);
  }

  async function restoreSavedModels(): Promise<boolean> {
    modelState = 'restoring';
    updateControls();
    setStatus(`Loading saved ${modelOptions[architecture].name}…`, 'idle', modelStatus);
    try {
      const signature = reviewedSignature;
      const takes = await collectTrainingExamples();
      const result = await model.restore(takes.map(trainingExampleKey), architecture);
      if (result.state === 'ready') {
        const savedKeys = new Set(result.exampleKeys);
        const fitted = takes.filter((take) => savedKeys.has(trainingExampleKey(take)));
        setReadyModel(fitted, true, fitted.length !== takes.length || signature !== reviewedSignature, result);
        return true;
      }
      if (result.state === 'stale') {
        modelState = 'stale';
        setStatus('Training examples changed. Select Update models when you’re ready.', 'idle', modelStatus);
        return false;
      }
      modelState = 'untrained';
      if (result.state === 'unavailable') {
        setStatus('Saved models could not be read from browser storage. Select Train models to fit your examples.', 'error', modelStatus);
      } else {
        setStatus('No saved models found. Select Train models to train on your saved examples.', 'idle', modelStatus);
      }
    } catch (error) {
      console.error('Could not restore the saved word models', error);
      modelState = 'untrained';
      setStatus('Could not load the saved models. Check your connection and reload to try again.', 'error', modelStatus);
    } finally {
      updateControls();
    }
    return false;
  }

  async function startWithStarter(): Promise<void> {
    const previousState = modelState;
    const previousMessage = modelStatus.textContent ?? '';
    modelState = 'restoring';
    updateControls();
    setStatus(`Loading ${starterModelOptions[architecture].name}…`, 'idle', modelStatus);
    try {
      const { loadStarterModel } = await import('./starter-model');
      starter = await loadStarterModel(architecture);
      modelState = 'ready';
      showReadyModel();
      window.setTimeout(() => {
        if (!starter) return;
        for (const other of modelArchitectures) {
          if (other !== architecture) void loadStarterModel(other).catch(() => undefined);
        }
      }, 0);
    } catch (error) {
      console.error('Could not load the starter model', error);
      modelState = previousState;
      setStatus(`Could not load ${starterModelOptions[architecture].name}. ${previousMessage}`, 'error', modelStatus);
    } finally {
      updateControls();
    }
  }

  async function trainModel(): Promise<void> {
    if (loadingExamples || active || rhythmBusy || modelBusy() || !canTrain() ||
        (modelState === 'ready' && !starter && !newExamples)) return;
    const wasReady = modelState === 'ready' && !starter;
    modelState = 'training';
    updateControls();
    try {
      const signature = reviewedSignature;
      const takes = await collectTrainingExamples();
      if (wasReady && trainingSignature(takes) === fittedSignature) {
        newExamples = signature !== reviewedSignature;
        modelState = 'ready';
        showReadyModel();
        return;
      }
      clearValidation();
      setStatus('Training models with your saved examples…', 'idle', modelStatus);
      const saved = await model.train(takes);
      setReadyModel(takes, saved, signature !== reviewedSignature);
    } catch (error) {
      console.error('Could not train the word model', error);
      modelState = starter ? 'ready' : 'untrained';
      clearValidation();
      setStatus(starter ? 'Training failed. You can still record with the starter model.' :
        'Could not train the Python models. Check your connection and try again.', 'error', modelStatus);
    } finally {
      updateControls();
    }
  }

  async function loadSavedExamples(): Promise<void> {
    await dataset.ready;
    syncReviewedExamples();
    const entries = dataset.entries.sort((a, b) => b.metadata.capturedAt.localeCompare(a.metadata.capturedAt));
    await Promise.all(cards.map(async (card) => {
      const matching = entries.filter(({ metadata }) => metadata.source === 'teach' && !metadata.discarded &&
        metadata.label?.laneId === card.laneId && metadata.label.word.trim().toLowerCase() === card.word);
      const takes = await Promise.allSettled(matching.map(async (archived) => ({
        ...decodeArchiveWav(await archived.wav.arrayBuffer()), archived,
      })));
      card.takes = takes.flatMap((result) => result.status === 'fulfilled' ? [result.value] : []).reverse();
    }));
    loadingExamples = false;
    updateControls();
    if (canTrain() && await restoreSavedModels()) return;
    if (!canTrain()) setStatus(`Record at least ${minimumTakes} examples of both words to train the model.`, 'idle', modelStatus);
    await startWithStarter();
  }

  async function matchWords(takes: VoiceTake[]) {
    return starter ? starter.match(takes) : model.match(takes, architecture);
  }

  function configuredLabels(): WordLabel[] {
    return cards.map(({ word, laneId }) => ({ word, laneId }));
  }

  function showTestMatch(prediction: WordPrediction): void {
    const drum = cards.find(({ laneId }) => laneId === prediction.laneId)?.drum;
    setStatus(`Closest match is “${prediction.word}” (${drum}).`, 'complete', modelStatus);
  }

  async function matchTake(take: VoiceTake, groupId: string): Promise<void> {
    const archived = dataset.add(take, { source: 'test', groupId, choices: configuredLabels() });
    modelState = 'matching';
    endSession('Matching your word…');
    try {
      const [match] = await matchWords([take]);
      const prediction = wordPrediction(match, architecture, papThreshold());
      dataset.update(archived, { prediction, model: (starter ? starterModelOptions : modelOptions)[architecture].id });
      modelState = 'ready';
      showTestMatch(prediction);
    } catch (error) {
      console.error('Could not match the test take', error);
      modelState = starter ? 'ready' : 'untrained';
      clearValidation();
      setStatus(starter ? 'Could not match the word. Try another test.' :
        'Could not match the word. Train the model again and retry the test.', 'error', modelStatus);
    }
    lastTest = archived;
    review.showTest(archived);
    updateControls();
  }

  function canCaptureRhythm(): boolean {
    return !active && modelState === 'ready';
  }

  function setRhythmBusy(busy: boolean): void {
    rhythmBusy = busy;
    if (busy) stopPreview();
    updateControls();
  }

  async function matchRhythm(takes: VoiceTake[]) {
    try {
      const { id, name } = (starter ? starterModelOptions : modelOptions)[architecture];
      const matches = takes.length ? await matchWords(takes) : [];
      const threshold = papThreshold();
      const predictions = matches.map((match) => wordPrediction(match, architecture, threshold));
      return { predictions, model: id, name };
    } catch (error) {
      modelState = starter ? 'ready' : 'untrained';
      clearValidation();
      setStatus(starter ? 'Could not match the rhythm. Try recording another take.' :
        'Could not match the rhythm. Train the model again to retry.', 'error', modelStatus);
      updateControls();
      throw error;
    }
  }

  function renderTakes(card: WordCard): void {
    const locked = controlsLocked();
    const rows = card.takes.map((take, index) => {
      const number = index + 1;
      const row = document.createElement('li');
      const play = document.createElement('button');
      play.type = 'button';
      play.disabled = locked;
      play.textContent = `Play take ${number}`;
      play.setAttribute('aria-label', `Play take ${number} for ${card.word}`);
      play.addEventListener('click', () => void playTake(take));

      const remove = document.createElement('button');
      remove.type = 'button';
      remove.disabled = locked;
      remove.textContent = 'Remove';
      remove.setAttribute('aria-label', `Remove take ${number} for ${card.word}`);
      remove.addEventListener('click', () => {
        if (active || rhythmBusy || modelBusy()) return;
        stopPreview();
        dataset.update(take.archived, { discarded: true });
        card.takes.splice(index, 1);
        invalidateModel();
        renderTakes(card);
        updateControls();
        const nextRow = card.list.children[Math.min(index, card.takes.length - 1)];
        (nextRow?.querySelector<HTMLButtonElement>('button:last-child') ?? card.record).focus();
        setStatus(`Take removed for “${card.word}”. Select Record to add a replacement.`);
      });
      row.append(play, remove);
      return row;
    });
    card.list.replaceChildren(...rows);
  }

  function stopPreview(): void {
    previewRequest += 1;
    preview?.stop();
    preview = undefined;
  }

  async function playTake(take: VoiceTake): Promise<void> {
    if (active || rhythmBusy) return;
    onPreview();
    stopPreview();
    const request = previewRequest;
    try {
      const context = await enableAudio();
      if (request !== previewRequest) return;
      const buffer = context.createBuffer(1, take.samples.length, take.sampleRate);
      buffer.copyToChannel(take.samples, 0);
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(context.destination);
      source.addEventListener('ended', () => {
        source.disconnect();
        if (preview === source) preview = undefined;
      }, { once: true });
      source.start();
      preview = source;
    } catch {
      if (request === previewRequest) setStatus('Could not play the take. Check your sound output and try again.', 'error');
    }
  }

  dataset.subscribe(syncReviewedExamples);
  updateControls();
  void loadSavedExamples();
  return { stopPreview, canCaptureRhythm, setRhythmBusy, matchRhythm, configuredLabels };
}
