# Boom Boom

**Turn a rhythm you say out loud into an editable drum loop.**

Boom Boom is a browser-based drum sequencer. Say **boom** for kick and **pap** for snare. The app detects each hit, classifies the sound, and places it on a 32nd-note grid with eight steps per beat. You can play the loop, edit the pattern, and download a MIDI file to use in your DAW.

**[Try Boom Boom in your browser](https://jazlaz.github.io/Boom-Boom/)**

![Boom Boom sequencer showing a recorded waveform, labeled hits, and kick and snare steps](docs/boom-boom-sequencer.png)

## Make a loop

1. Set the tempo with **Tap** or enter a BPM, then choose **1 bar** or **2 bars**.
2. Click **Record rhythm** and allow microphone access. Wait through the two-bar count-in. The first detected word starts beat one.
3. Try **boom · pap · boom boom · pap**. Play back your voice, review the detected clips, and click grid cells to add or remove hits.
4. Choose drum sounds, adjust swing, and click **Download MIDI** to take the pattern into your DAW.

Random Forest is ready when you open the app. You can switch to KNN, Linear SVM, or RBF SVM to see how each model classifies the same recording. To personalize recognition, record at least 10 examples of each word in **Teach**, then select **Train models**. Use **Actual word** under a detected clip to confirm or correct its label for future training or validation.

## How it works

- **Detection and timing.** An AudioWorklet captures microphone audio. The app measures room noise, detects individual sounds, and places each hit in the grid cell where its attack begins. Amber marks show the first and fifth steps of each eight-step beat. Drag **Snap strength** up or right to widen the shaded areas that can snap to those steps. The app updates the current take and shows how many hits moved. Set it to 0% to use each attack's own cell. **Noise floor** lets you run detection again on the current take.
- **Feature extraction and classification.** The app summarizes the start, middle, and end of each clip using mel-frequency cepstral coefficients (MFCCs). Depending on the classifier, it also measures changes in the spectrum, changes in the MFCCs, or energy in different frequency bands. The starter models run in TypeScript. Personal models train in a browser worker using scikit-learn through Pyodide. [Feature extraction](src/speech-features.ts) · [Starter models](src/starter-model.ts) · [Training worker](src/word-model-worker.ts)
- **Training and evaluation.** The starter models were trained from one speaker’s recordings with synthetic variations in pitch, formants, and duration. Labeled rhythm and test clips from the same take stay together when split into training and validation. The synthetic tests measure robustness to those variations. Accuracy on new speakers still needs real-world testing. [Augmentation](scripts/augment-voices.py) · [Validation split](src/review-split.ts)

## Run locally

Use Node.js 24 and npm.

```sh
git clone https://github.com/Jazlaz/Boom-Boom.git
cd Boom-Boom
npm ci
npm run dev
```

Open the localhost URL printed by Vite. To build and serve the production bundle locally, run `npm run build` followed by `npm run preview`.

The hosted app keeps recordings, labels, and personal models in your browser. The local development server also saves WAV clips and labels to the Git-ignored `dataset/` directory. The repository ships the trained starter model files. [Starter model training script](scripts/train-starter.py)
