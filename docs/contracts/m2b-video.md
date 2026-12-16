# M2.5 stage contracts — real video in, dubbed MP4 out

Scope: make video dubbing real everywhere, including machines without an ffmpeg binary on
PATH. The doctrine export path (`-c:v copy`, AAC audio, `AI-dubbed` metadata, SRT) is unchanged;
what changes is where the ffmpeg executable comes from and who decodes the audio.

| Contract | Input | Output | Law enforced | Test |
| --- | --- | --- | --- | --- |
| ffmpeg resolution | env `GOODDUB_FFMPEG` → PATH → imageio-ffmpeg bundled binary | executable path, loud error if none | no silent degradation; works on Colab (apt ffmpeg) and bare VMs (bundled) | `test_ffmpeg_binary_resolution_chain` |
| Video probe | MP4 with video+audio | kind=video, duration, codec names, sha256 | probe works without ffprobe on PATH | `test_probe_real_mp4_without_ffprobe_binary` |
| Audio extraction | video file | 16 kHz mono PCM16 `input.wav` | identical bytes for identical input (deterministic); longer than 0 s | `test_extract_audio_real_mp4_deterministic` |
| Dubbed MP4 mux | source video + dubbed wav + srt | MP4 with **copied video stream** (same codec as source), AAC audio, `AI-dubbed` metadata, SRT sidecar | video is never re-encoded; provenance embedded | `test_mux_dubbed_copies_video_stream_and_labels_metadata` |
| Session video path | `SessionConfig(source_path=clip.mp4)` | session extracts audio itself, then runs A–H unchanged | one code path for WAV and MP4 | `test_session_accepts_video_source_end_to_end` |
| Loud failure | no av, no ffmpeg anywhere | `RuntimeError` naming the missing piece | never a fake result | `test_missing_toolchain_fails_loudly` |

License note (ADR-008): ffmpeg is LGPL-2.1+; GoodDub never vendors or redistributes it — on
Colab it is the platform binary, elsewhere it is PyAV's bundled libs (already required by
faster-whisper) or the BSD-licensed `imageio-ffmpeg` fallback executable.
