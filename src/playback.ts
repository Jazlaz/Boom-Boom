import type { DrumSound } from './drums';
import { stepsPerBeat, swingCycleSteps, swungStep } from './rhythm-timing';

interface PlaybackSettings {
  tempo: number;
  steps: number;
  swing: number;
}

interface ScheduledStep {
  step: number;
  time: number;
}

const lookahead = 0.1;
const schedulerInterval = 25;

export class Playback {
  private context?: AudioContext;
  private master?: GainNode;
  private readonly buffers = new Map<string, AudioBuffer>();
  private readonly sources = new Set<AudioBufferSourceNode>();
  private timer?: number;
  private playRequest = 0;
  private nextTime = 0;
  private nextStep = 0;
  private visibleStep = -1;
  private readonly scheduled: ScheduledStep[] = [];

  constructor(
    private readonly settings: () => PlaybackSettings,
    private readonly notesAt: (step: number) => DrumSound[],
  ) {}

  async start(): Promise<void> {
    this.stop();
    const request = this.playRequest;
    const context = await this.enableAudio();
    if (request !== this.playRequest) return;

    this.nextStep = 0;
    this.nextTime = context.currentTime + 0.04;
    this.schedule(context);
    this.timer = window.setInterval(() => this.schedule(context), schedulerInterval);
  }

  stop(): void {
    this.playRequest += 1;
    window.clearInterval(this.timer);
    this.timer = undefined;
    for (const source of this.sources) source.stop();
    this.sources.clear();
    this.scheduled.length = 0;
    this.visibleStep = -1;
  }

  async preview(sound: DrumSound): Promise<void> {
    const request = this.playRequest;
    const context = await this.enableAudio();
    if (request === this.playRequest) this.playSound(context, sound, context.currentTime);
  }

  currentStep(): number {
    if (!this.context) return -1;

    const now = this.context.getOutputTimestamp?.().contextTime || this.context.currentTime;
    while (this.scheduled.length > 0 && this.scheduled[0].time <= now) {
      this.visibleStep = this.scheduled.shift()!.step;
    }
    return this.visibleStep;
  }

  async enableAudio(): Promise<AudioContext> {
    if (!this.context) {
      const context = new AudioContext();
      const master = context.createGain();
      master.gain.value = 0.46;
      master.connect(context.destination);
      this.context = context;
      this.master = master;
    }

    if (this.context.state !== 'running') await this.context.resume();
    return this.context;
  }

  private schedule(context: AudioContext): void {
    this.currentStep();
    const { tempo, steps, swing } = this.settings();
    const stepDuration = 60 / tempo / stepsPerBeat;
    const swingCycleDuration = swingCycleSteps * stepDuration;
    const now = context.currentTime;

    if (this.nextTime < now) {
      // Skip complete swing cycles after a delayed timer while keeping the subdivision phase.
      const missedCycles = Math.floor((now - this.nextTime) / swingCycleDuration);
      this.nextStep += swingCycleSteps * missedCycles;
      this.nextTime += swingCycleDuration * missedCycles;
    }

    while (this.nextTime < now + lookahead) {
      const step = this.nextStep % steps;
      if (this.nextTime >= now) {
        for (const sound of this.notesAt(step)) this.playSound(context, sound, this.nextTime);
        this.scheduled.push({ step, time: this.nextTime });
      }
      const phase = this.nextStep % swingCycleSteps;
      this.nextTime += stepDuration * (swungStep(phase + 1, swing) - swungStep(phase, swing));
      this.nextStep += 1;
    }
  }

  private playSound(context: AudioContext, sound: DrumSound, time: number): void {
    let buffer = this.buffers.get(sound.id);
    if (!buffer) {
      buffer = sound.createBuffer(context);
      this.buffers.set(sound.id, buffer);
    }

    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.master!);
    source.addEventListener('ended', () => {
      source.disconnect();
      this.sources.delete(source);
    }, { once: true });
    this.sources.add(source);
    source.start(time);
  }
}
