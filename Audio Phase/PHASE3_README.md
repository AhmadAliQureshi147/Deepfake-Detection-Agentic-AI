# Phase 3 — Agentic audio deepfake evaluation

This note is the Phase 3 plan for the GUARD audio crew. It records what Phase 1 and Phase 2 already measured, then defines how the agentic system is tested on those same ASVspoof 2019 clips.

Phase 3 has not been scored yet. The goal of the phase is to test whether the agentic system deals with clean and damaged audio better than the seven detectors in the earlier phases. That claim is allowed only after the Phase 3 workbook is filled from real runs on the same files.

## 1. What the earlier phases measured

Both earlier workbooks are in this folder.

| File | Phase | Audio |
|---|---|---|
| `Comparative_Baseline_Evaluation.xlsx` | Phase 1 | Clean ASVspoof 2019 |
| `Phase2_Results.xlsx` | Phase 2 | The same kind of clips after six damage conditions |

Seven published detectors were used in both phases:

1. WavLM-Base
2. Wav2Vec2-Base
3. AASIST
4. AASIST-L
5. RawNet2
6. RawGAT-ST
7. LFCC-LCNN

Fake is the positive class. Each detector cutoff was chosen on clean development clips and then frozen. ROC-AUC, PR-AUC, and EER do not use that cutoff. Lower EER is better.

### Phase 1 — clean audio

The clean test used 7,355 genuine clips and 7,355 fake clips. The workbook ranks detectors by macro-F1, the average of genuine F1 and fake F1.

| Rank by macro-F1 | Detector | Macro-F1 | Accuracy | EER | ROC-AUC | Fake recall | Genuine recall |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | WavLM-Base | 96.6% | 96.6% | 2.35% | 0.997 | 94.1% | 99.1% |
| 2 | Wav2Vec2-Base | 96.5% | 96.6% | 1.40% | 0.997 | 93.3% | 99.8% |
| 3 | AASIST | 95.9% | 96.0% | 0.83% | 0.999 | 92.1% | 99.8% |
| 4 | AASIST-L | 95.8% | 95.8% | 0.94% | 0.999 | 91.7% | 99.8% |
| 5 | RawNet2 | 92.8% | 92.8% | 4.96% | 0.987 | 86.2% | 99.4% |
| 6 | RawGAT-ST | 92.7% | 92.7% | 1.44% | 0.998 | 85.8% | 99.6% |
| 7 | LFCC-LCNN | 90.8% | 90.9% | 6.70% | 0.981 | 82.3% | 99.5% |

WavLM-Base is first by macro-F1. AASIST is first by EER and ROC-AUC. Every detector rarely called a genuine clip fake. The errors were mostly fake clips called genuine. LFCC-LCNN missed 1,301 of 7,355 fake clips. WavLM-Base missed 434.

WavLM-Base and Wav2Vec2-Base were not significantly different on accuracy (McNemar p = 0.88). WavLM-Base was significantly better than AASIST on accuracy (p = 0.002). AASIST and AASIST-L were not significantly different (p = 0.32).

### Phase 2 — damaged audio

Phase 2 used 800 genuine clips and 800 fake clips, 16 kHz, 16-bit WAV. Six conditions were applied:

| Condition | Starred level used for the robustness rank |
|---|---|
| Lossy compression | MP3 16 kbps |
| Re-encoding | 3 passes at 64 kbps |
| Background noise | Pink noise at 10 dB |
| Reverberation | RT60 0.5 s |
| Bandwidth limitation | Band-pass 300–3400 Hz |
| Short duration | 1 second from speech start |

Other levels were also scored, including Opus, more re-encode passes, other noise levels, longer reverb, and clips down to 0.5 s. MUSAN was not available, so noise was pink and white noise. The room was a synthetic impulse response. Training was not repeated across seeds. Listen-check files were exported, and the workbook says a person has not listened to them.

The Phase 2 workbook concludes:

- Most robust detector: LFCC-LCNN
- Most vulnerable detector: WavLM-Base
- Hardest starred condition: short duration

That robustness rank is the smallest average drop from each detector’s own clean score. It is not the clean ranking. LFCC-LCNN was the weakest clean detector and dropped less. WavLM-Base was the best clean detector by macro-F1 and dropped the most.

| Robustness rank | Detector | Mean damaged macro-F1 | Mean macro-F1 drop |
|---|---|---:|---:|
| 1 | LFCC-LCNN | 73.5% | 17.5 points |
| 2 | RawNet2 | 71.8% | 20.4 points |
| 3 | RawGAT-ST | 71.5% | 21.7 points |
| 4 | Wav2Vec2-Base | 72.2% | 25.0 points |
| 5 | AASIST | 69.6% | 26.1 points |
| 6 | AASIST-L | 68.6% | 27.1 points |
| 7 | WavLM-Base | 67.9% | 28.9 points |

Starred-level macro-F1:

| Detector | MP3 16 kbps | 3 re-encodes | Pink noise 10 dB | Reverb 0.5 s | Phone band | 1 second |
|---|---:|---:|---:|---:|---:|---:|
| WavLM-Base | 94.7% | 97.2% | 49.1% | 35.1% | 87.6% | 43.7% |
| Wav2Vec2-Base | 93.1% | 98.1% | 67.2% | 33.9% | 94.6% | 46.3% |
| AASIST | 98.0% | 95.5% | 59.7% | 34.0% | 96.1% | 34.4% |
| AASIST-L | 97.5% | 95.7% | 47.0% | 33.7% | 94.7% | 43.0% |
| RawNet2 | 94.2% | 92.6% | 49.7% | 67.4% | 87.9% | 39.2% |
| RawGAT-ST | 96.2% | 93.3% | 73.0% | 34.4% | 92.3% | 39.9% |
| LFCC-LCNN | 86.1% | 91.6% | 60.8% | 81.3% | 85.0% | 36.0% |

Compression and re-encoding barely hurt. Noise, reverb, and short clips caused the large drops. Across the starred levels, the mean false-positive rate rose by 40.6 points. The mean fake-miss rate did not rise. The usual damaged-audio error was a genuine clip called fake.

At reverb 0.5 s, WavLM-Base, Wav2Vec2-Base, AASIST, AASIST-L, and RawGAT-ST had ROC-AUC below 0.50, so the ranking inverted. The Phase 2 sanity sheet marks several of those reverb rows as a possible processing problem. Those inverted rows stay provisional until that check is cleared.

## 2. What Phase 3 is

Phase 3 tests the audio crew that is already built in this repository. It does not retrain the seven Phase 1 detectors, and it does not replace their workbooks.

The live upload path is `api/audio/runner.py`. A speech file is decoded to 16 kHz mono, the agents run, and fusion returns one of three answers:

- Real speech
- Fake speech
- Inconclusive speech type

The local detector on this machine is Spectra-AASIST3 (`AUDIO_LOCAL_MODEL=spectra`). The cloud detector is Modulate. In fusion, Modulate counts three times as much as Spectra (`CLOUD_WEIGHT = 3.0`). The fusion score runs from 0, real speech, to 1, fake speech. A clip is Real speech when that score is at most 0.40, Fake speech when it is at least 0.60, and Inconclusive otherwise, or when the audio is unreliable or the detectors dispute at least 35% of the duration.

The seven Phase 1 detectors are not loaded by this upload path. Their Excel scores are the baseline. They are not Phase 3 scores.

A second agent set in `api/audio/forensic_agents.py` is not called by the upload. Phase 3 scores the upload agents only.

### Agents on the upload path

| Agent | Role in the test | Can it produce AUC and EER? |
|---|---|---|
| AI Forensics Orchestrator | Orders the checks. Uses Grok ranking when the LLM brain is on and ranking succeeds. Otherwise uses the fixed order. | No |
| Local Audio Deepfake Detection | Spectra-AASIST3 window scores | Yes, from the Spectra score |
| Cloud Audio Verification | Modulate timed frames | Yes, only when Modulate returns frames |
| Audio Integrity and Metadata | Duration, codec, sample rate, bitrate | No |
| Acoustic Quality and Enhancement | Active audio, noise, bandwidth, clipping, unreliable flag | No |
| Spectral Forensics | Flux, phase error, harmonic support | No |
| Temporal Analysis | Pauses, level steps, repeated segments | No |
| Prosodic Analysis | Pitch, periodic fraction, energy peaks | No |
| Segment Localisation | Intervals flagged Fake | No. Report flagged seconds against the true label. |
| Audio Splicing Detection | Sample jumps, phase breaks, noise-floor shifts | No |
| Evidence Fusion | Combines Spectra and Modulate into the score and the three-way verdict | Yes, from the fusion score |
| LLM Forensic Reasoning | Ranks the evidence. Does not change the score or the verdict. | No |
| Forensic Report Writer | Writes the final summary. The verdict must match fusion. | No |

Acoustic agents describe the recording. A pause count, a pitch value, or a splice cue is not a fake vote.

### Current blockers before a full Phase 3 run

- Cloud Audio Verification returned HTTP 401 on the last check. The Modulate key was rejected. Until a working key returns frames, fusion uses Spectra only, and the result is a Spectra-only system.
- The LLM brain does not change the verdict. All checks still run. Grok only changes scheduling and the reasoning text.
- The project README still describes Pellav3 as the local audio model. This Phase 3 plan follows the current `.env` setting, Spectra-AASIST3.

## 3. Phase 3 goal

The goal is to show, on the same ASVspoof 2019 clean clips and the same Phase 2 damaged files, whether the agentic system gives better results than the seven detectors.

“Better” means all of the following, declared before the run:

1. On the clean clips, the fusion score has higher ROC-AUC and lower EER than the Phase 1 detectors, and strict accuracy is higher.
2. On the damaged files, at the six starred levels, macro-F1 is higher, the drop from clean is smaller, or worst-case macro-F1 is higher.
3. Coverage stays high. A gain that appears only after Inconclusive clips are removed is not a win.
4. The cloud agent actually returned scores. A Spectra-only run can be reported, and it must be labeled Spectra-only.

If the measured rows do not meet that rule, the workbook reports the measured result. It does not rewrite the goal as a finding.

## 4. Data

Use the same clip identities and labels as the earlier phases.

| Set | Source | What is scored |
|---|---|---|
| Clean | Phase 1 clean ASVspoof 2019 test clips | Every genuine and fake clip used in `Comparative_Baseline_Evaluation.xlsx` |
| Damaged | Phase 2 files | The same 800 genuine and 800 fake clips, at every Phase 2 condition and level already scored in `Phase2_Results.xlsx` |

Do not create a new damage recipe. The damaged file given to the agentic system must be the same file the seven detectors already scored.

Keep the true label out of the agent input. The label is used only after the run, to fill the metric sheets.

Check the ASVspoof terms before sending clips to Modulate or any other cloud API. A cloud call uploads the clip to an outside server.

## 5. Frozen system

Freeze these before the first test clip:

- `AUDIO_LOCAL_MODEL=spectra` and the Spectra ONNX file
- Modulate key, and the fusion weight of 3.0
- Real cutoff 0.40 and Fake cutoff 0.60
- Inconclusive rules: unreliable audio, no usable detector score, or dispute of at least 35%
- LLM brain setting for the run
- The metric definitions in this note

Do not change a cutoff after looking at Phase 3 labels.

Run two recorded modes if both are needed:

| Mode | LLM brain | What it is for |
|---|---|---|
| Score mode | none | Accuracy, AUC, EER, and the agent measurement sheets |
| Agent mode | grok | The same scores, plus orchestrator order and reasoning columns |

The verdict, fusion score, AUC, and EER should match across the two modes. If they differ, that clip is a fault.

## 5.1 Three seeds

Phase 3 uses three seeds: **0, 1, and 2**. Seed 0 is the Phase 2 seed, so one run stays comparable with the existing Phase 2 files.

A seed does not make Spectra, Modulate, OrukZero, or fusion more accurate. The same WAV gives the same score again. Scoring the same saved files three times is not three seeds. Those three runs would repeat the same result.

Three seeds are useful only when a random step is generated again:

| Seed | What changes | What stays the same |
|---|---|---|
| 0 | The existing Phase 2 damaged files | Clean Phase 1 files |
| 1 | New noise and new synthetic reverb, made with seed 1 | The same clip IDs and the same clean files |
| 2 | New noise and new synthetic reverb, made with seed 2 | The same clip IDs and the same clean files |

Clean audio has no noise seed and no room seed. The clean score does not change across the three seeds. Report the clean result once.

For each damaged condition that uses noise or reverb, score all three generated sets. Then report mean and standard deviation of macro-F1, ROC-AUC, EER, FPR, and FNR across seeds 0, 1, and 2.

Compression, re-encoding, bandwidth limitation, and short duration do not use a noise seed. Those files stay the Phase 2 files unless a new random step is added and written on the Overview sheet.

If the 400-file Modulate sample is drawn again, use the same three seeds and save the clip IDs for each seed. Do not mix the three samples into one unlabeled row.

The headline comparison with Phase 2 uses seed 0, because that is the damaged audio the seven detectors already scored. Seeds 1 and 2 show whether the damaged-audio result stays similar when the noise and reverb change. A good result on seed 0 alone is not enough if seeds 1 and 2 fall clearly lower.

## 6. Workbook

Save the Phase 3 results as `Audio Phase/Phase3_Results.xlsx`. Do not overwrite the Phase 1 or Phase 2 workbooks.

### Sheet: Overview

State the frozen settings, the clip counts, whether Modulate succeeded, whether the LLM brain was on, and the win rule from section 3. Leave the winner blank until the metric sheets are filled.

### Sheet: Clip results

One row per clip, condition, and level.

| Column | Content |
|---|---|
| Clip ID | Same ID as Phase 1 or Phase 2 |
| True label | Genuine or Fake |
| Attack | A07 to A19 for fake clips, blank for genuine |
| Condition | Clean, or the Phase 2 condition name |
| Level | clean, or the Phase 2 level name |
| Starred | yes or no |
| LLM brain | none or grok |
| Spectra score | Local synthetic score |
| Modulate score | Cloud score, or blank on failure |
| Modulate HTTP status | 200, 401, or the returned status |
| Fusion score | Weighted score, 0 real to 1 fake |
| System verdict | Real speech, Fake speech, or Inconclusive speech type |
| Confidence | Moderate or Limited |
| Human review | yes or no |
| Dispute fraction | Share of duration where the detectors disagree |
| Correct | yes only when the verdict matches the true label |
| Inconclusive | yes or no |
| Runtime ms | Full investigation time |

### Sheet: Clean comparison

One row for each of the seven detectors, then one row for the agentic system. Use the Phase 1 clean clips.

| Column | Meaning |
|---|---|
| System | Detector name, or Agentic system |
| Accuracy | Correct forced genuine/fake decisions divided by all clips |
| Precision | Fake precision |
| Recall | Fake recall |
| Specificity | Genuine recall |
| F1 | Fake F1 |
| Macro-F1 | Average of genuine F1 and fake F1 |
| ROC-AUC | From the continuous score |
| PR-AUC | From the continuous score |
| EER | Lower is better |
| Fake recall | Fake clips called fake |
| Genuine recall | Genuine clips kept |
| Coverage | Share of clips answered Real or Fake |
| Inconclusive rate | Share answered Inconclusive |
| Strict accuracy | Correct three-way answers divided by all clips. Inconclusive counts as not correct. |
| Genuine called fake | Count |
| Fake missed | Count |

For the seven detectors, coverage is 100% and the Inconclusive rate is 0%. For the agentic system, ROC-AUC, PR-AUC, and EER use the fusion score on every clip, including clips later labeled Inconclusive. Strict accuracy is the fair accuracy comparison, because the seven detectors always answer.

Also report Spectra alone, and Modulate alone when it returned scores, on this same sheet or on the detector sheets below. The headline Phase 3 row is the fused agentic verdict.

### Sheet: Three-way counts

Make one block for clean audio and one block for each starred Phase 2 level.

| True label | Called Real | Called Fake | Inconclusive |
|---|---:|---:|---:|
| Genuine | | | |
| Fake | | | |

### Sheet: Damaged comparison

One row per condition, level, and system. Include the seven Phase 2 detectors and the agentic system.

| Column | Meaning |
|---|---|
| Condition | Phase 2 condition |
| Level | Phase 2 level |
| Starred | yes or no |
| System | Detector name, or Agentic system |
| Macro-F1 | Forced-score macro-F1 |
| FPR | Genuine clips called fake |
| FNR | Fake clips called genuine |
| ROC-AUC | Continuous score |
| EER | Continuous score |
| Macro-F1 drop | Clean macro-F1 minus this level’s macro-F1, in points |
| Coverage | Agentic system only; 100% for the seven detectors |
| Inconclusive rate | Agentic system only |
| Strict accuracy | Inconclusive counts as not correct |

### Sheet: Robustness rank

| Column | Meaning |
|---|---|
| Rank | 1 is the smallest vulnerability under the declared rule |
| System | Seven detectors plus the agentic system |
| Mean damaged macro-F1 | Mean over the starred levels |
| Worst-case macro-F1 | Lowest starred-level macro-F1 |
| Mean drop | Mean starred-level drop |
| Maximum drop | Largest starred-level drop |
| Mean coverage | Agentic system coverage; 100% for the detectors |

Use the same starred levels as Phase 2.

### Sheet: Agent status

One row per clip, condition, and agent.

| Column | Content |
|---|---|
| Clip ID | |
| Condition | |
| Level | |
| Agent | One of the 13 upload agents |
| Status | completed, skipped, or error |
| Summary | Agent summary text |
| Time ms | |

Cloud Audio Verification stays on this sheet when it fails. An HTTP 401 row is the result.

### Sheet: Agent summary

| Agent | Condition | Completed | Skipped | Error | Mean time ms |
|---|---|---:|---:|---:|---:|

### Sheet: Metadata

Clip ID, condition, level, duration, sample rate, codec, bitrate, channels.

### Sheet: Quality

Clip ID, condition, level, true label, active seconds, quiet fraction, clipping fraction, noise floor, SNR proxy, bandwidth, decay tail, unreliable.

### Sheet: Spectral

Clip ID, condition, level, true label, median flux, median phase error, mean supported harmonics.

### Sheet: Temporal

Clip ID, condition, level, true label, pause count, level-step count, repeated-pair count.

### Sheet: Prosody

Clip ID, condition, level, true label, median pitch, pitch span in semitones, periodic fraction, energy peaks per second.

### Sheet: Splicing

Clip ID, condition, level, true label, sample-jump count, phase-break count, noise-floor-shift count, boundary found.

### Sheet: Segments

Clip ID, condition, level, true label, interval count, fake-flagged count, fake-flagged seconds.

### Sheet: Damage response

For each measurement agent, show how the measure moves from clean audio to each starred level.

| Agent | Measure | Clean genuine mean | Clean fake mean | Starred genuine mean | Starred fake mean |
|---|---|---:|---:|---:|---:|

This sheet shows that the agent noticed the damage. It is not a deepfake accuracy sheet.

### Sheet: Spectra

Usable windows, fake windows, genuine score, synthetic score, then ROC-AUC and EER for Spectra alone, on clean audio and on each damaged level.

### Sheet: Modulate

Usable windows, fake windows, provider score, HTTP status. Compute ROC-AUC and EER only for clips that returned frames. If every call is 401, the sheet says so and leaves the metrics blank. With a $20 Modulate budget, this sheet covers the 400-file sample in section 9.1, and the sheet states that sample size.

### Sheet: Fusion

Fusion score, verdict, confidence, dispute fraction, contradiction text, human review.

### Sheet: LLM

| Column | Content |
|---|---|
| Clip ID | |
| Condition | |
| Level | |
| LLM brain | none or grok |
| Orchestrator source | Grok ranking, or fixed rule |
| Check order | Returned order |
| Reasoning status | completed, or fallback |
| Reasoning facts | Ranked evidence lines |
| Writer summary | Final report text |
| Verdict changed by LLM | Must be no |

### Sheet: Per-attack miss

Same layout as the Phase 2 sheet: condition, level, system, attack, fake clips, fake missed, fake-miss rate. Attacks are A07 to A19.

### Sheet: Runtime

Mean, median, and 95th percentile seconds per clip for the agentic system, on clean audio and on the starred levels. Phase 1 already reports detector time. The agentic system runs several agents, so its time is expected to be higher. Report the time. Do not drop slow clips from the accuracy sheets.

## 7. How the metrics are computed

**Fusion score.** Use the duration-weighted fusion score already returned by the system. 0 is real speech. 1 is fake speech.

**ROC-AUC, PR-AUC, EER.** Compute these from that score, with fake as the positive class, on every clip that received a score. Do not drop Inconclusive clips from these three metrics.

**Forced macro-F1.** For comparison with the earlier workbooks, also turn the fusion score into genuine or fake with one frozen cutoff, and compute the same macro-F1 used in Phase 1 and Phase 2. Record that cutoff on the Overview sheet before the test labels are scored. The three-way verdict stays on the count sheet. Do not mix three-way accuracy and forced macro-F1 in one column.

**Strict accuracy.** A clip is correct only when Genuine is answered Real speech, or Fake is answered Fake speech. Inconclusive is not correct.

**Decided accuracy.** Correct answers divided by clips that were not Inconclusive. Always publish coverage beside it.

**Drop.** Clean macro-F1 minus damaged macro-F1, in percentage points, using the same macro-F1 definition on both sides.

## 8. LLM brain

The UI default is `llm_brain=none`. Phase 3 agent mode sends `grok`.

Audio ranking uses `CURSOR_API_KEY`. The older `OPENAI_API_KEY` value in this project was rejected by xAI. Ranking success is a recorded column, not an assumption.

The language model receives evidence summaries. It does not receive the true label, and it does not set Real, Fake, or Inconclusive.

Calling Grok on all 14,710 Phase 1 clips and every Phase 2 damaged copy will be slow. The score sheets do not depend on that call. If every clip cannot be sent through Grok, run agent mode on the full clean set and on the six starred damaged levels, and say so on the Overview sheet.

## 9. Cloud check

The code calls Modulate at `https://platform.modulate.ai/api/velma-2-synthetic-voice-detection-batch`. A working response contains timed frames with `synthetic`, `non-synthetic`, or `no-content`.

Modulate starter credits are enough for a pilot. They are not enough for the full Phase 1 and Phase 2 file count. Detection is priced at $0.25 per hour of audio, with a minimum of $0.05 per call. These ASVspoof clips are short, so each Modulate call costs that $0.05 minimum.

Spectra runs on this PC and can score the full clean set and the full damaged set at no API cost. Modulate is limited by the credit budget.

## 9.1 Modulate budget of $20

$20 divided by $0.05 is **400 Modulate calls**. Use half genuine clips and half fake clips. Use the six starred damage levels. Do not spread 400 files across all 26 damage levels.

Phase 2 has 1,600 clips at each damage level, 800 genuine and 800 fake. The 26 damaged levels together are 41,600 files. Scoring every damaged file on Modulate would cost about $2,080 at the $0.05 minimum. The $20 budget cannot cover that.

### Scenario 1 — clean and damaged both

Use this scenario when the cloud row must appear on both clean audio and damaged audio. Spectra still scores every file. Modulate scores this 400-file sample.

| Set | Genuine | Fake | Files | Cost |
|---|---:|---:|---:|---:|
| Clean | 80 | 80 | 160 | $8 |
| MP3 16 kbps | 20 | 20 | 40 | $2 |
| 3 re-encodes | 20 | 20 | 40 | $2 |
| Pink noise 10 dB | 20 | 20 | 40 | $2 |
| Reverb 0.5 s | 20 | 20 | 40 | $2 |
| Phone band | 20 | 20 | 40 | $2 |
| 1 second | 20 | 20 | 40 | $2 |
| Total | 200 | 200 | 400 | $20 |

### Scenario 2 — damaged audio only

Use this scenario only when clean audio is scored by Spectra alone. All Modulate credits go to damaged files.

| Starred damage | Genuine | Fake | Files | Cost |
|---|---:|---:|---:|---:|
| MP3 16 kbps | 33 | 33 | 66 | $3.30 |
| 3 re-encodes | 33 | 33 | 66 | $3.30 |
| Pink noise 10 dB | 33 | 33 | 66 | $3.30 |
| Reverb 0.5 s | 33 | 33 | 66 | $3.30 |
| Phone band | 33 | 33 | 66 | $3.30 |
| 1 second | 34 | 34 | 68 | $3.40 |
| Total | 199 | 199 | 398 | $19.90 |

Two credits stay unused, because 400 does not split into equal genuine and fake counts on every level. This scenario gives more damaged files per condition than Scenario 1. Clean audio then has no Modulate score.

### Which scenario to use

Use Scenario 1 when the Phase 3 report needs a cloud score on clean audio and on damaged audio. Use Scenario 2 only when clean audio will be scored by Spectra alone.

Draw the sample once and keep the clip IDs. Score those same IDs with Spectra, Modulate, and the seven earlier detectors. The Modulate sheet and the fused row for that sample must state the file count. A 400-file Modulate result is not a Modulate result on all 14,710 clean clips or all 41,600 damaged files.

If a new Modulate account still has unused starter credits, those credits can add calls on top of the $20. Count the credits in the account before the run. Do not assume the starter credits are still there.

A replacement cloud API is useful only if it returns a score that can be stored in the same frame fields fusion already reads: start, end, verdict, and confidence. Sightengine speech detection is not on the free Sightengine plan. The Sightengine keys in this project are for the image check.

Do not add a second cloud score into the Phase 3 headline row unless that provider was frozen into the system before the run.

## 9.2 OrukZero free cloud API

OrukZero is a free cloud API for synthetic-speech detection. It checks whether English speech sounds human or AI-generated. That is the same kind of task as audio deepfake detection. It does not identify the speaker, and a `human` result does not prove the file is genuine.

This app does not call OrukZero yet. An OrukZero score is a separate cloud column. It is not the current Modulate agent, and it is not part of the fused headline row unless it is wired in and frozen before the run.

### What the API returns

Endpoint: `POST https://speech-api.oruk.ai/v1/audio/synthetic-speech` with `model=orukzero`.

| Field | Meaning |
|---|---|
| `prediction` | `human` or `synthetic` |
| `synthetic_score` | Uncalibrated score from 0 to 1 |
| `threshold` | Fixed cutoff `0.5` |
| `duration` | Clip length in seconds |
| `segments` | Scores for windows of up to 6 seconds |
| `model_revision` | Model version that scored the file |

OrukZero does not return Inconclusive. The API label stays in its own column. The Phase 3 report still uses the three system labels, with a frozen custom rule on `synthetic_score`:

| `synthetic_score` | Phase 3 label |
|---|---|
| 0.40 or lower | Real speech |
| 0.60 or higher | Fake speech |
| Above 0.40 and below 0.60 | Inconclusive speech type |

These are the same cutoffs as the agentic fusion score. A score in the middle is not forced into Real or Fake. If the API call fails, the clip is skipped and is not labeled Real.

The same three-label rule applies to any other cloud API that returns only a fake score and no Inconclusive class. Keep the provider’s own label beside the Phase 3 label. Do not replace the provider label with the custom label.

### Limits

- Free with an active Oruk account. The docs say it uses no credits.
- English speech only
- 1 to 60 seconds
- WAV, FLAC, OGG, or MP3
- At most 12 MiB
- 60 requests per minute
- No M4A/AAC, silent audio, or remote URL

The Phase 2 **0.5 second** clips are below the 1-second minimum and cannot be sent. The 1-second clips can be sent.

### Full Scenario 1 and Scenario 2

The 400-file cap in section 9.1 is a Modulate cost limit. It is not an OrukZero limit. Because OrukZero is free, it can score the full sets, not only those samples.

| Plan | Files | OrukZero time at 60 calls per minute |
|---|---:|---|
| Scenario 1 sample | 400 | About 7 minutes |
| Scenario 2 sample | 398 | About 7 minutes |
| Full Phase 1 clean set | 14,710 | About 4 hours, if every clip is 1 to 60 seconds |
| Six starred damage levels | 9,600 | About 2.7 hours, except clips shorter than 1 second |
| All 26 damage levels | 41,600 | About 12 hours, with the same length limits |
| Full clean set plus all damaged files | 56,310 | About 16 hours, with the same length limits |

OrukZero can fulfill Scenario 1 and Scenario 2, and it can also score the full clean and damaged sets. Clips outside 1 to 60 seconds stay unscored by OrukZero and must be counted as skipped.

### Published accuracy

Oruk does not publish an ASVspoof 2019 result for OrukZero. The API page says no universal accuracy figure is advertised. There is no published OrukZero EER, accuracy, or fake-recall number on the ASVspoof 2019 test used in Phase 1.

The publisher’s own evaluation page reports a different test: 4,096 English recordings from the ASVspoof5 development set, model revision `2026-10-05-adapt-216`, evaluated 6 October 2026.

| Measure | Publisher result |
|---|---|
| Human recordings correctly identified | 2,043 of 2,048, 99.76% |
| AI recordings detected | 2,019 of 2,048, 98.58% |
| All recordings handled correctly | 4,062 of 4,096, 99.17% |

That page says the test is a subset of ASVspoof5, not the official evaluation set, and not ASVspoof 2019. A later generator test on the same page was weaker for some current voices, including Cartesia Sonic and Deepgram Aura-2, and phone-line audio raised false alarms on human recordings.

Those publisher numbers do not show that OrukZero finds real and fake speech better on ASVspoof 2019. That comparison can be made only after OrukZero is run on the same Phase 1 clean clips and the same Phase 2 damaged files, and the result is written beside the seven detectors.

## 10. Order of work

1. Confirm Spectra scores one clean clip.
2. Replace the Modulate key and confirm one clean clip returns HTTP 200 and frames.
3. Freeze the settings in section 5.
4. Run Spectra and the local agents on the clean Phase 1 clips.
5. Run Spectra and the local agents on the Phase 2 damaged files, every level already present in `Phase2_Results.xlsx`. This is seed 0.
6. For noise and reverb only, generate the same clip IDs again with seeds 1 and 2, score those files, and report mean and standard deviation across the three seeds.
7. Spend the $20 Modulate budget on Scenario 1 or Scenario 2 in section 9.1, and record the clip IDs.
8. If OrukZero is used, score every eligible clip from 1 to 60 seconds, including the full clean set and the damaged levels other than 0.5 seconds, and keep OrukZero in its own column.
9. Fill `Phase3_Results.xlsx` from those runs.
10. Compare the agentic row with the seven detector rows using the win rule in section 3.
11. Write the conclusion from the filled sheets.

## 11. What a later reader should not do

- Do not copy Phase 1 or Phase 2 detector numbers into the agentic row.
- Do not give Temporal, Prosody, Spectral, Splicing, Metadata, or Quality an AUC or fake-recall rank against WavLM-Base.
- Do not drop Inconclusive clips and then compare the remaining accuracy with detectors that always answered.
- Do not retune the fusion cutoffs on the test labels.
- Do not describe a Spectra-only run as a Modulate result.
- Do not treat the publisher’s ASVspoof5 OrukZero numbers as an ASVspoof 2019 result.
- Do not treat three scorings of the same saved files as three seeds.
- Do not hide a middle cloud score by forcing it into Real speech or Fake speech.
- Do not treat the Phase 3 goal as a result before `Phase3_Results.xlsx` exists.
