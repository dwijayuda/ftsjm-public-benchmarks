# FTSJM public singing benchmark

One bounded CPU-only research run; no FRT source changes, private audio, secrets, Suno calls or paid runners. Owner authorized isolated public execution. This repository contains only public-data benchmark code and evidence.

## Fixed protocol

VocalSet v1.2 (Wilkins, Seetharaman, Wahl and Pardo, ISMIR 2018), CC BY 4.0: https://doi.org/10.5281/zenodo.1442513 ; https://creativecommons.org/licenses/by/4.0/ . Public mirror: mblackman/vocalset-vowel-voicebanks at c48ab544e94e9788fec11be52b365026bb4a017c.

- m1_long_straight_a.wav: 897668 bytes, Git blob b3bfef541e00ea71a9da01c46156e8a006da44d1, 448812 original mono PCM16 samples, 0 dB target/interference.
- m2_long_straight_e.wav: 846106 bytes, Git blob 568bb40aadb570eb0641968fd1723e8f2fe6a45e, 423031 original mono PCM16 samples, -6 dB.
- Verify original bytes before decode; center crop eight seconds at native 44.1 kHz, stereo duplicate, no target downsampling, filtering, codec or pitch alteration. Fixed earlier synthetic backgrounds: 16 kHz seed 81092026, first 8s repeating background for m1, last 8s changing background for m2, resample 441/160, right channel 0.85 times left. Match ratio by RMS and peak-normalize the entire mixture and both sources together only when necessary.
- HT Demucs checkpoint 955717e8-8726e21a.th, SHA-256 8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4. Official filename prefix plus corroborating pinned mirrors. Narrow restricted weights-only loader; no unrestricted fallback. CPU three threads, one interop thread, seed 0, shifts 0, split true, overlap .25, segment 4s.
- Both cases must meet SI-SDR >= 8 dB, improvement >= 6 dB, signed target projection gain 0.5 through 1.5. Record all four stem projections and reconstruction error. Numerical failure must be distinguished from execution failure; preserve both cases and failures, no threshold tuning.
- Scope: two sustained-vowel recorded-source tests against controlled synthetic interference only. Training overlap unknown, no general singing/music-domain performance, Javanese vocal attribution, lyric timing, or release acceptance claim. The previous reduced-band negative result remains intact.

Scientific continuity: FRT PR #77 exact head a0762f4b1d55ae55dc1e652fae1a471842e239e3; checkpoints #7606615755, #7606835745, #7606995369, #7607100780. Remote code is a public-only extraction of the previously fixed benchmark mathematics, fixture construction and restricted loader; local private archive checks remain separate. No change to existing acceptance gates.

Workflow: standard public ubuntu-24.04 hosted CPU, one job, 15-minute timeout, short artifact retention. Artifacts contain only numerical results, public-source acquisition receipts, environment and execution logs, no audio or model binary. No scheduled execution or automatic retries. Record actual evidence before drawing any scientific conclusion.
