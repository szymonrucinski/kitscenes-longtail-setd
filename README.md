# Training-free six-camera world modeling, 2nd place at KITScenes LongTail 2026

[![NeurIPS 2026: 2nd place](https://img.shields.io/badge/NeurIPS%202026-2nd%20place-1F5FBF)](#result)
[![Training-free](https://img.shields.io/badge/training-free-2E7D32)](docs/pipeline.md#what-training-free-means-here)
[![PQ 100.00](https://img.shields.io/badge/PQ-100.00-1D2433)](docs/metrics.md)
[![EMC x MMS 3.640](https://img.shields.io/badge/EMC%20%C3%97%20MMS-3.640-1D2433)](docs/metrics.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

Team Sound & Vision finished 2nd in the KITScenes LongTail Challenge at NeurIPS 2026, World Modeling track. We trained nothing. We ran pretrained Wan 2.2 TI2V-5B as it is, regenerated the camera clips whose motion disagreed with the other cameras, and kept a new clip only when OneAlign rated it at least as good as the old one.

<p align="center">
  <img src="assets/hero-six-camera.gif" width="672" alt="Six generated camera views of one snowy road scene, front row and rear row">
  <br><sub>Final submission Set-D, scene 0000058. Six generated camera views, 25 frames at 5 fps.</sub>
</p>

## Result

| Entry | PQ | EMC | MMS | EMC × MMS | L2 mean / median (m) |
|---|---|---|---|---|---|
| Set-C (first upload) | 100.00 | 0.50 | 5.81 | 2.880 | 3.03 / 2.27 |
| **Set-D (final, 2nd place)** | **100.00** | **0.63** | **5.81** | **3.640** | 3.03 / 2.27 |

Both entries score PQ 100.00 on all 7 scenario types. Set-C and Set-D ship byte-identical trajectories, so the gain from 2.880 to 3.640 came from the videos alone. The EMC values are the rounded official figures.

<p align="center"><img src="assets/results.svg" width="900" alt="Bar chart: EMC × MMS 2.880 for Set-C and 3.640 for Set-D. Histogram of 319 quality gate margins with median plus 3.37."></p>

## The idea

The challenge asks for 5 seconds of a rare driving scene: six camera videos and one planned trajectory, for each of 400 test scenarios. The leaderboard ranks by picture quality, PQ, and breaks ties with EMC × MMS. EMC checks that the videos move the way the plan says. MMS scores the plan itself.

Each camera is generated on its own, so one view can drive differently from the others. In our first base package the front and rear yaw barely agreed. Our local measurement gave a correlation of +0.03 to +0.08, against about +0.9 in real video. We fixed this with three training-free steps.

- **Regenerate the camera that disagrees.** A check on optical flow, with no labels, finds scenes where front and rear yaw disagree. We regenerate one of the two cameras from the real past: 3 real frames, interpolated to 9 frames and locked as 3 clean latent frames.
- **Never accept a worse clip.** A new clip replaces the old one only if its OneAlign score is not lower at 1 fps and on all 25 frames. Of 460 regenerated clips, 319 passed and 292 of those truly changed.
- **Pick the plan with the best expected MMS.** For each scene we score 8 Alpamayo2-Super plans and 1 plan from our simple kinematic planner against each other. We keep the plan with the highest weighted expected MMS.

<p align="center"><img src="assets/pipeline.svg" width="900" alt="Pipeline: S1b base package, Set-C side and rear regeneration, Set-D front and rear regeneration, with the OneAlign gate and the expected-MMS trajectory pick feeding in"></p>

## Before and after

<p align="center">
  <img src="assets/setc-vs-setd.gif" width="608" alt="Scene 0000004, front and rear cameras. Left Set-C, right Set-D.">
  <br><sub>Scene 0000004. Left: Set-C. Right: Set-D, where the front and rear clips were regenerated from the real past. Both new clips passed the quality gate.</sub>
</p>

## How the final package is built

| Layer | Clips | What it changed |
|---|---|---|
| S1b base | 1,695 | Wan 2.2 TI2V-5B clips started from the last past frame, with a light unsharp mask |
| Set-C wave | 413 | Slow side and rear clips, regenerated. 413 of the 416 regenerated clips remain. |
| Set-D wave | 292 | Front or rear clips, regenerated where the yaw disagreed. Night scenes were not changed. |
| Total | 2,400 | 400 scenarios, 6 cameras each |

[docs/pipeline.md](docs/pipeline.md) explains each stage and why it works.

## Repository map

```text
assets/          README graphics: two GIFs, the pipeline SVG, and the results SVG
docs/            method, metrics, and rebuild guide, plus the submission records: checksums, changed clips, gate margins
presentation/    7-slide deck as HTML and PDF, the 3-minute voice-over script, and its fonts
src/             every script, Slurm job, pinned requirement file, and frozen data file, in one flat folder
```

[docs/reproduce.md](docs/reproduce.md#what-is-in-src) lists every file in `src/` and what it does.

## Reproduce

Reproduction needs the gated challenge data, the pretrained checkpoints, and H100 GPUs. Regeneration is not bit-exact, because GPU kernels and library versions change pixels. Follow [docs/reproduce.md](docs/reproduce.md) for the environment, the checkpoints, and the job order.

## Presentation

- [presentation/setd-deck.pdf](presentation/setd-deck.pdf) has the 7 slides.
- [presentation/index.html](presentation/index.html) is the live deck. Open it in a browser. Press N for notes and R to restart the GIFs.
- [presentation/script.md](presentation/script.md) is the 3-minute voice-over, 478 words.
- [presentation/CHECK.md](presentation/CHECK.md) maps every number on the slides to its source.

## Credits

- Video generation: [Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers), pretrained weights as released.
- Picture quality gate: [OneAlign](https://huggingface.co/q-future/one-align).
- Trajectory candidates: Alpamayo2-Super, pretrained, 8 samples per scene.
- Optical flow: RAFT-large from torchvision.
- Challenge, data, and official metric code: the organisers' [KITScenes LongTail Challenge Space](https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge). Apart from the two SRAC classifier functions from the dataset card, which the local EMC proxy needs, this repository does not copy their code. Get the MMS reference implementation from the Space and save it as `src/mms_official.py`.

## Citation

```bibtex
@misc{rucinski2026kitsceneslongtail,
  title  = {Training-free six-camera world modeling for the KITScenes LongTail Challenge},
  author = {Ruci{\'n}ski, Szymon and {Team Sound \& Vision}},
  note   = {2nd place, KITScenes LongTail Challenge, World Modeling track, NeurIPS 2026},
  year   = {2026}
}
```

## License

The code and docs are under the [MIT License](LICENSE). The generated clips come from the challenge data, so check the challenge terms before you reuse them. The model weights keep their own licenses.
