import { normalizeVolume } from './audio-normalization';
import type { Dataset, DatasetEntry, WordLabel } from './dataset';
import { scheduleMetronome } from './metronome';
import { Microphone, microphoneError } from './microphone';
import { copyAudioFrame, type RhythmAudio, type RhythmClassification, type RhythmClip } from './rhythm-audio';
import { detectRhythm, placeRecordedHit, rhythmGapFrames, type DetectedHit, type RhythmSource } from './rhythm-detection';
import {
  audibleTime, beatsPerBar, countInBars, countInBeats, firstWordLead, onsetAtDownbeat, outputDelay,
  rhythmTiming, stepAtOnset, stepsPerBar, stepsPerBeat,
  type RhythmSettings, type RhythmTiming,
} from './rhythm-timing';
import type { VoiceTake } from './speech-features';
import { encodeWav } from './wav';
import { WordDetector } from './word-detector';
import { withPapThreshold } from './word-prediction';

const releaseTime = 0.45;
const firstWordWait = 5;

export interface RhythmHit {
  laneId: string;
  step: number;
}

export type RhythmUpdate = 'new-take' | 'classification' | 'snap';

interface RhythmOptions {
  enableAudio: () => Promise<AudioContext>;
  settings: () => RhythmSettings;
  noiseFloorScale: () => number;
  snapStrength: () => number;
  canRecord: () => boolean;
  onBusyChange: (busy: boolean, keepNoiseFloor?: boolean) => void;
  classify: (takes: VoiceTake[]) => Promise<RhythmClassification>;
  apply: (hits: RhythmHit[], steps: number, audio: RhythmAudio, update: RhythmUpdate) => number;
  currentAudio: () => RhythmAudio | undefined;
  keepAudio: (audio: RhythmAudio) => void;
  undo: () => void;
  dataset: Dataset;
  labels: () => WordLabel[];
}

interface Recording {
  settings: RhythmSettings;
  id: string;
  detector: WordDetector;
  noiseFloorScale: number;
  mic: Microphone;
  takes: DetectedHit[];
  context?: AudioContext;
  capture?: Capture;
  stopCountIn?: () => void;
  timer?: number;
  animation?: number;
}

interface Capture {
  cue: RhythmTiming;
  timing?: RhythmTiming;
  samples: Float32Array<ArrayBuffer>;
  sampleRate: number;
  firstSample: number;
  firstFrameTime?: number;
  listenFrom: number;
  earliestStart: number;
  latestStart: number;
  delay: number;
}

interface TakeHistory {
  source: RhythmSource;
  original: { scale: number; takes: DetectedHit[]; clips: DatasetEntry[] };
  displayed: { scale: number; takes: DetectedHit[] };
}

export function setupRhythm(options: RhythmOptions) {
  const controls = document.querySelector<HTMLElement>('#rhythm-capture')!;
  const recordButton = document.querySelector<HTMLButtonElement>('#record-rhythm')!;
  const undoButton = document.querySelector<HTMLButtonElement>('#undo-rhythm')!;
  const meter = document.querySelector<HTMLDivElement>('#rhythm-meter')!;
  const beatLights = [...meter.querySelectorAll('span')];
  const status = document.querySelector<HTMLParagraphElement>('#rhythm-status')!;
  const history = new WeakMap<RhythmAudio, TakeHistory>();
  let queuedPreview: { audio: RhythmAudio; scale: number } | undefined;
  let previewTimer: number | undefined;
  let active: Recording | undefined;
  let matching = false;
  let previousBeat = -1;

  recordButton.addEventListener('click', () => {
    if (active) {
      archivePartial(active);
      stop(active, 'Recording cancelled.');
    }
    else if (!matching && options.canRecord()) void start();
  });
  undoButton.addEventListener('click', () => {
    options.undo();
    clearUndo();
    recordButton.focus();
    setStatus('Previous pattern restored.', 'done');
  });

  window.addEventListener('pagehide', () => {
    if (active) stop(active, 'Recording cancelled.');
  });

  function setStatus(message: string, state: 'idle' | 'capture' | 'done' | 'error'): void {
    controls.dataset.state = state;
    if (status.textContent !== message) status.textContent = message;
  }

  function clearUndo(): void {
    undoButton.hidden = true;
  }

  function refresh(): void {
    const ready = options.canRecord();
    recordButton.disabled = !active && (matching || !ready);
    recordButton.textContent = active ? 'Cancel' : matching ? 'Matching…' : 'Record rhythm';
    undoButton.disabled = Boolean(active) || matching;
    if (!active && !matching && controls.dataset.state === 'idle') {
      const instruction = 'Your first word around the end of the count-in sets beat 1.';
      setStatus(ready ? instruction : 'Teach words and train the model to record a rhythm.', 'idle');
    }
  }

  async function start(): Promise<void> {
    const noiseFloorScale = options.noiseFloorScale();
    const recording: Recording = {
      settings: options.settings(),
      id: crypto.randomUUID(),
      detector: new WordDetector(rhythmGapFrames, noiseFloorScale),
      noiseFloorScale,
      mic: new Microphone({ echoCancellation: false }),
      takes: [],
    };
    active = recording;
    setStatus('Opening the microphone. Allow access if your browser asks.', 'capture');
    options.onBusyChange(true);
    refresh();

    try {
      const context = await recording.mic.start(options.enableAudio, (frame, sampleRate, time) => {
        processFrame(recording, frame, sampleRate, time);
      }, () => {
        if (active !== recording) return;
        archivePartial(recording);
        stop(recording, 'Microphone input stopped. Reconnect it and try again.', 'error');
      });
      if (active !== recording || !context) return;
      recording.context = context;
      setStatus('Stay quiet for a moment while the mic measures the room.', 'capture');
      watchInput(recording, 5);
    } catch (error) {
      if (active === recording) stop(recording, microphoneError(error), 'error');
    }
  }

  function watchInput(recording: Recording, seconds: number): void {
    window.clearTimeout(recording.timer);
    recording.timer = window.setTimeout(() => {
      if (active === recording) stop(recording, 'Microphone input stalled. Check your input and try again.', 'error');
    }, seconds * 1000);
  }

  function processFrame(recording: Recording, frame: Float32Array, sampleRate: number, time: number): void {
    if (active !== recording || !recording.context) return;
    const capture = recording.capture;
    if (!capture) {
      if (recording.detector.push(frame, time)?.kind === 'ready') startCountIn(recording, recording.context, sampleRate);
      return;
    }

    copyAudioFrame(capture.samples, frame, Math.round(time * sampleRate) - capture.firstSample);
    const noteTime = time - capture.delay;
    if (noteTime < capture.listenFrom) return;
    capture.firstFrameTime ??= noteTime;
    const detection = recording.detector.push(frame, noteTime, frame.length / sampleRate);
    if (detection?.kind === 'take') {
      if (!capture.timing) {
        const start = firstWordStart(capture, detection.onsetTime);
        const { cue } = capture;
        if (start !== undefined) capture.timing = { ...cue, start, end: start + (cue.end - cue.start) };
      }
      const hit = capture.timing && placeRecordedHit(detection, sampleRate, capture.timing);
      if (hit) recording.takes.push(hit);
    }
    if (noteTime >= (capture.timing?.end ?? capture.latestStart) + releaseTime) {
      const timing = capture.timing ?? capture.cue;
      void finish(recording, capture, timing);
    }
  }

  function firstWordStart(capture: Capture, onset?: number): number | undefined {
    if (onset === undefined || onset > capture.latestStart) return;
    if (onsetAtDownbeat(onset, capture.earliestStart, capture.sampleRate) !== undefined) return onset;
  }

  function startCountIn(recording: Recording, context: AudioContext, sampleRate: number): void {
    // The metronome centers its clicks on these same beat times.
    const cue = rhythmTiming(recording.settings, context.currentTime + 0.08);
    const earliestStart = cue.start - firstWordLead(cue);
    // Leave enough audio for the detector's 60 ms lead-in plus one 10 ms frame.
    const listenFrom = earliestStart - 0.07;
    const delay = outputDelay(context) + recording.mic.inputLatency;
    const firstSample = Math.round((listenFrom + delay) * sampleRate);
    const endSample = Math.round((cue.end + firstWordWait + delay + releaseTime + 0.01) * sampleRate);
    const capture: Capture = {
      cue,
      samples: new Float32Array(endSample - firstSample),
      sampleRate,
      firstSample,
      listenFrom,
      earliestStart,
      latestStart: cue.start + firstWordWait,
      delay,
    };
    recording.capture = capture;
    recording.stopCountIn = scheduleMetronome(context, cue.countIn, cue.beat, { beats: countInBeats });
    watchInput(recording, cue.end - cue.countIn + firstWordWait + delay + releaseTime + 2);
    setStatus(`Count-in · bar 1 of ${countInBars}.`, 'capture');
    animate(recording, context, capture);
  }

  function trimAudio(recording: Recording, capture: Capture, timing: RhythmTiming, tailEnd = timing.end): RhythmAudio {
    const { sampleRate, firstSample, delay, samples } = capture;
    const downbeat = Math.round((timing.start + delay) * sampleRate) - firstSample;
    const firstHitStart = recording.takes[0]?.startTime ?? timing.start;
    const first = Math.max(0, Math.min(downbeat, Math.round((firstHitStart + delay) * sampleRate) - firstSample));
    const barEnd = Math.round((timing.end + delay) * sampleRate) - firstSample;
    const end = Math.round((tailEnd + delay) * sampleRate) - firstSample;
    const take = samples.slice(first, end);
    normalizeVolume(take);
    const tailSamples = Math.max(0, take.length - (barEnd - first));
    return { samples: take, sampleRate, bars: recording.settings.bars, leadSamples: downbeat - first, tailSamples };
  }

  function clipTiming(hit: DetectedHit, timing: RhythmTiming) {
    return {
      step: stepAtOnset(hit.onsetTime, timing, options.snapStrength()),
      stepsPerBeat,
      startSeconds: hit.startTime - timing.start,
      endSeconds: hit.endTime - timing.start,
      onsetSeconds: hit.onsetTime - timing.start,
    };
  }

  function archive(recording: Recording, audio: RhythmAudio, timing: RhythmTiming, partial = false): DatasetEntry[] {
    const groupId = recording.id;
    const { tempo, bars } = recording.settings;
    options.dataset.add(audio, {
      source: 'rhythm-take', groupId, tempo, bars,
      leadSamples: audio.leadSamples, tailSamples: audio.tailSamples, partial,
    }, groupId);
    const choices = options.labels();
    return recording.takes.map((take) =>
      options.dataset.add(take, {
        source: 'rhythm-clip', groupId, choices, partial, ...clipTiming(take, timing),
      }),
    );
  }

  function archivePartial(recording: Recording): void {
    const { capture, context } = recording;
    if (!capture || !context) return;
    const timing = capture.timing ?? capture.cue;
    const end = Math.min(timing.end, context.currentTime - capture.delay);
    if (end <= timing.start) return;
    archive(recording, trimAudio(recording, capture, { ...timing, end }), timing, true);
  }

  function animate(recording: Recording, context: AudioContext, capture: Capture): void {
    if (active !== recording) return;
    const { cue } = capture;
    const now = audibleTime(context, performance.now());
    const start = capture.timing?.start ?? firstWordStart(capture, recording.detector.pendingOnset);
    let beat = -1;
    if (now < cue.start) {
      beat = Math.floor((now - cue.countIn) / cue.beat);
    } else if (start !== undefined) {
      beat = countInBeats + Math.max(0, Math.floor((now - start) / cue.beat));
    }
    if (beat !== previousBeat) {
      previousBeat = beat;
      const bar = Math.floor(beat / beatsPerBar);
      const captureBar = bar - countInBars + 1;
      const countingIn = bar >= 0 && bar < countInBars;
      const capturing = captureBar >= 1 && captureBar <= recording.settings.bars;
      const beatInBar = countingIn || capturing ? beat % beatsPerBar : -1;
      meter.classList.toggle('is-counting-in', countingIn);
      beatLights.forEach((light, index) => light.classList.toggle('is-current', index === beatInBar));
      if (beat === countInBeats - 1) {
        setStatus('Count-in · last beat. Start on the next beat.', 'capture');
      } else if (countingIn) {
        setStatus(`Count-in · bar ${bar + 1} of ${countInBars}.`, 'capture');
      } else if (capturing) {
        setStatus(`Recording · bar ${captureBar} of ${recording.settings.bars}.`, 'capture');
      } else if (captureBar > recording.settings.bars) {
        setStatus('Finishing the take…', 'capture');
      } else if (now >= cue.start) {
        setStatus('Listening · say your first word.', 'capture');
      }
    }
    recording.animation = requestAnimationFrame(() => animate(recording, context, capture));
  }

  function closeMic(recording: Recording): void {
    active = undefined;
    recording.stopCountIn?.();
    recording.mic.stop();
    window.clearTimeout(recording.timer);
    if (recording.animation !== undefined) cancelAnimationFrame(recording.animation);
    beatLights.forEach((light) => light.classList.remove('is-current'));
    meter.classList.remove('is-counting-in');
    previousBeat = -1;
  }

  function stop(recording: Recording, message: string, state: 'done' | 'error' = 'done'): void {
    closeMic(recording);
    setStatus(message, state);
    options.onBusyChange(false);
    refresh();
  }

  async function finish(recording: Recording, capture: Capture, timing: RhythmTiming): Promise<void> {
    // Detection already waits for the last word to finish. Keep that audio in the replay and archive.
    const tailEnd = recording.takes.reduce((end, { endTime }) => Math.max(end, endTime), timing.end);
    const audio = trimAudio(recording, capture, timing, tailEnd);
    const clips = archive(recording, audio, timing);
    audio.clips = clips.map((archived) => ({ ...archived, archived }));
    const { delay, sampleRate, firstSample } = capture;
    const firstFrameTime = capture.firstFrameTime ?? capture.listenFrom;
    const first = Math.round((firstFrameTime + delay) * sampleRate) - firstSample;
    const end = Math.round((timing.end + delay + releaseTime + 0.01) * sampleRate) - firstSample;
    const source = {
      samples: capture.samples.subarray(first, end), sampleRate, firstFrameTime, timing,
      earliestFirstOnset: Math.max(capture.earliestStart, recording.takes[0]?.startTime ?? timing.start),
      roomNoise: recording.detector.roomNoise ?? 0,
    };
    const original = { scale: recording.noiseFloorScale, takes: recording.takes, clips };
    history.set(audio, { source, original, displayed: original });
    if (!recording.takes.length) {
      options.keepAudio(audio);
      stop(recording, 'No words detected. Play the voice take to check your input.', 'error');
      return;
    }

    const restoreFocus = document.activeElement === recordButton;
    closeMic(recording);
    await match(audio, recording.takes);
    if (restoreFocus && document.activeElement === document.body && !recordButton.disabled) recordButton.focus();
  }

  async function reclassify(): Promise<void> {
    if (active || matching || !options.canRecord()) return;
    const audio = options.currentAudio();
    const take = audio && history.get(audio);
    if (!audio || !take?.displayed.takes.length) return;
    options.onBusyChange(true);
    await match(audio, take.displayed.takes);
  }

  function previewPapThreshold(threshold: number): void {
    const audio = options.currentAudio();
    const take = audio && history.get(audio);
    const classification = audio?.classification;
    if (active || matching || !audio || !take || !classification ||
        !classification.predictions.some(({ score }) => score?.kind === 'pap')) return;
    const predictions = classification.predictions.map((prediction) => withPapThreshold(prediction, threshold));
    applyClassification(audio, take.displayed.takes, { ...classification, predictions }, 'classification');
  }

  function previewSnapStrength(): void {
    const audio = options.currentAudio();
    const take = audio && history.get(audio);
    if (active || matching || !audio?.classification || !take) return;
    const strength = options.snapStrength();
    const moved = take.displayed.takes.some(({ onsetTime }, index) =>
      stepAtOnset(onsetTime, take.source.timing, strength) !== audio.clips?.[index]?.metadata.step);
    if (moved) applyClassification(audio, take.displayed.takes, audio.classification, 'snap');
  }

  function previewNoiseFloor(): void {
    const audio = options.currentAudio();
    if (active || !audio || !history.has(audio)) return;
    queuedPreview = { audio, scale: options.noiseFloorScale() };
    window.clearTimeout(previewTimer);
    previewTimer = window.setTimeout(() => {
      previewTimer = undefined;
      flushPreview();
    }, 60);
  }

  function flushPreview(): void {
    if (previewTimer !== undefined || matching || active || !queuedPreview) return;
    const { audio, scale } = queuedPreview;
    queuedPreview = undefined;
    const take = history.get(audio);
    if (!take || audio !== options.currentAudio() || !options.canRecord() || scale === take.displayed.scale) return;

    const { source, original } = take;
    const takes = scale === original.scale ? original.takes : detectRhythm(source, scale);
    const clips = takes.map((hit): RhythmClip => {
      const metadata = clipTiming(hit, source.timing);
      const archived = original.clips.find(({ metadata: clip }) =>
        Math.abs((clip.startSeconds ?? Infinity) - metadata.startSeconds) < 0.001 &&
        Math.abs((clip.endSeconds ?? Infinity) - metadata.endSeconds) < 0.001);
      return { metadata, wav: archived?.wav ?? encodeWav(hit), archived };
    });
    options.onBusyChange(true, true);
    void match(audio, takes, { scale, clips });
  }

  async function match(audio: RhythmAudio, takes: DetectedHit[], preview?: { scale: number; clips: RhythmClip[] }): Promise<void> {
    const firstMatch = !audio.classification;
    matching = true;
    setStatus(preview ? 'Checking the take at this noise floor…' : firstMatch ? 'Matching your rhythm…' : 'Reclassifying your take…', 'capture');
    refresh();
    try {
      const classification = await options.classify(takes);
      const { predictions, model } = classification;
      if (preview && queuedPreview?.audio === audio && queuedPreview.scale !== preview.scale) return;
      if (preview) {
        audio.clips = preview.clips;
        const take = history.get(audio);
        if (take) take.displayed = { scale: preview.scale, takes };
      } else if (firstMatch) {
        audio.clips?.forEach(({ archived }, index) => {
          if (archived) options.dataset.update(archived, { prediction: predictions[index], model });
        });
      }
      if (firstMatch && !takes.length) {
        options.keepAudio(audio);
        setStatus('No hits detected at this noise floor.', 'done');
        return;
      }
      applyClassification(audio, takes, classification, firstMatch ? 'new-take' : 'classification');
    } catch (error) {
      if (firstMatch) options.keepAudio(audio);
      console.error('Could not match the recorded rhythm', error);
      setStatus('Could not classify the take. Try recording another rhythm.', 'error');
    } finally {
      matching = false;
      options.onBusyChange(false);
      refresh();
      flushPreview();
    }
  }

  function applyClassification(audio: RhythmAudio, takes: DetectedHit[], classification: RhythmClassification, update: RhythmUpdate): void {
    const timing = history.get(audio)?.source.timing;
    if (!timing) return;
    audio.classification = classification;
    const strength = options.snapStrength();
    const hits: RhythmHit[] = [];
    let pulled = 0;
    for (const [index, { onsetTime }] of takes.entries()) {
      const step = stepAtOnset(onsetTime, timing, strength);
      if (step === undefined) continue;
      if (step !== stepAtOnset(onsetTime, timing, 0)) pulled += 1;
      const clip = audio.clips?.[index];
      if (clip && clip.metadata.step !== step) clip.metadata = { ...clip.metadata, step };
      hits.push({ laneId: classification.predictions[index].laneId, step });
    }
    const count = options.apply(hits, audio.bars * stepsPerBar, audio, update);
    if (update === 'new-take') undoButton.hidden = false;
    setStatus(count
      ? `${classification.name} · ${count} ${count === 1 ? 'hit' : 'hits'} · ${pulled} pulled to steps 1 or 5.`
      : 'No hits detected at this noise floor.', 'done');
  }

  refresh();
  return { refresh, clearUndo, reclassify, previewNoiseFloor, previewPapThreshold, previewSnapStrength };
}
