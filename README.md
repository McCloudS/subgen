# Subgen

[![Sponsor](https://img.shields.io/badge/Sponsor-GitHub-ea4aaa.svg)](https://github.com/sponsors/McCloudS) [![Donate](https://img.shields.io/badge/Donate-PayPal-green.svg)](https://www.paypal.com/donate/?hosted_button_id=SU4QQP6LH5PF6) [![mermeow](https://img.shields.io/badge/Hosted-mermeow-7b5cff.svg)](https://mermeow.com)
<img src="icon.svg" width="200" alt="Subgen">

> [!TIP]
> **No GPU? No problem.** [mermeow](https://mermeow.com) is a hosted Bazarr Whisper provider built on Subgen. Paste one URL into Bazarr and get subtitles without running anything yourself, and translate them into any language. Free hours to try it, and it helps fund Subgen. [More below](#mermeow).

<details>
<summary><strong>Updates:</strong></summary>

27 Dec 2026: New `COHERE_MODEL` setting (off by default): transcribe with Cohere Transcribe 2 instead of Whisper in 14 languages. On our 33 English test files it made fewer mistakes than `large-v3-turbo-q5_0` (13.3% vs 15.4% of words) and was faster. See [Cohere Transcribe](#cohere-transcribe).  
Queue changes, mostly by [ngallodev](https://github.com/ngallodev): with `SKIP_IF_TARGET_SUBTITLES_EXIST` on, a job that waited in the queue is skipped if its subtitle appeared in the meantime; `/batch` says why nothing was queued; `/status` shows queue totals; `docker stop` lets subgen save its queue; Plex and Jellyfin tokens are no longer written to the queue file; and uploads no longer hang when they join a job that is just finishing.

27 Dec 2026: Fixed quiet dialogue going missing with whisper.cpp. The check that removes text Whisper invents over silence was too strict for films with a quiet mix.

23 Dec 2026: A subtitle file now only counts for a video if its name is the video's name, optionally followed by a dot and more (`Movie.srt`, `Movie.en.srt`). Before, `episode2.en.srt` also counted for `episode.mkv`. Names without that dot, like `Movie English.srt` or `Movie-en.srt`, no longer count, so those videos may get new subtitles on the next scan; rename the files to `Movie.en.srt` to keep them skipped.  
Also new: the log shows progress for whisper.cpp jobs, `WHISPER_CPP_DTW=True` times words more accurately after pauses (slower, off by default), and translations that `large-v3-turbo` and `distil-*` models can't do are refused instead of saving subtitles in the wrong language. `TRANSCRIBE_OR_TRANSLATE=transcribe_only` refuses all translations. Jellyfin webhooks can queue the next episode, season or series (`QUEUE_NEXT_EPISODE`, `QUEUE_SEASON`, `QUEUE_SERIES`).

12 Dec 2026: [mermeow](#mermeow) can now translate subtitles into any language through Bazarr's OpenAI-compatible translator, not just into English.

6 Dec 2026: New `SPEECH_CHECK` (default `True`) turns off just the speech check: lines Whisper was unsure of, with no speech detected under them, are kept instead of dropped. The speech check can drop real dialogue that Silero doesn't hear, mostly whispering and short exclamations over noise; set `SPEECH_CHECK=False` if you'd rather fix a bad line than lose a real one. Loop and invented-credit removal stay on. With `DEBUG=True` every dropped line is logged with its time and text.

29 Nov 2026: Stronger hallucination filtering with whisper.cpp: a speech check (Silero, after transcription), a check for passages that repeat themselves, and more invented credits. Each job now logs a short quality summary and warns when a result looks wrong. Queued files now survive a restart (`QUEUE_FILE`).

Nov 2026: **Subgen now uses whisper.cpp.** Every image runs whisper.cpp, on NVIDIA (CUDA), Intel and AMD GPUs including integrated graphics (Vulkan), and CPU, on amd64 and arm64, plus a new whisper.cpp image for NVIDIA Jetson. On NVIDIA it is faster than faster-whisper at the same accuracy and uses less VRAM: on a Tesla P4 with large-v3-turbo and matched settings, about 1.35x faster than faster-whisper int8 (what `compute_type=auto` picks on that card) and 2x faster than float32. (This note first said "about twice as fast" across the board. That test left faster-whisper's `condition_on_previous_text` on while whisper.cpp ran without it, which made faster-whisper about a third slower.) Models download again on first start; see [Upgrading from stable-ts](#-upgrading-from-stable-ts) for everything that changes. `:amd` now points to the Vulkan image (the ROCm image is retired). The images no longer include faster-whisper; standalone installs still use it unless `whisper-cli` is installed. The previous stable-ts version is preserved, unsupported, on the [`legacy-stable-ts`](https://github.com/McCloudS/subgen/tree/legacy-stable-ts) branch. Fixes found by end-to-end testing: whisper.cpp couldn't read video files from webhooks, `/batch` or folder scans; `/asr` ignored its `output` parameter and always returned SRT (now `txt`, `vtt`, `tsv` and `json` work); Bazarr's raw audio (`encode=false`) failed on whisper.cpp. Subtitles keep hyphens, wrap every line at 42 characters and pace cues like professional subtitles. `WHISPER_THREADS` now sizes itself for whisper.cpp. New `HALLUCINATION_FILTER` (on by default) removes phrases Whisper loops over music and invented credits like "Transcription by CastingWords". Language detection now skips the first 90 seconds by default (`DETECT_LANGUAGE_OFFSET`), past most opening themes. See [Speed, memory and concurrent transcriptions](#-speed-memory-and-concurrent-transcriptions).

8 Jun 2026: Dropped `stable-ts-whisperless` (archived upstream). Subgen now drives `faster-whisper` directly with a built-in Netflix-style subtitle segmenter. New tuning variables: `MAX_LINE_LENGTH`, `GAP_SPLIT_SECS`, `VAD_FILTER`. Removed `CUSTOM_REGROUP` and `WORD_LEVEL_HIGHLIGHT` — these were stable-ts-specific and no longer have any effect.

7 Jun 2026: Fixed a bug where files containing only a **forced** embedded subtitle track were incorrectly treated as having full subtitle coverage and skipped. Forced tracks cover only a small fraction of dialogue (typically foreign-language inserts) and should not count as full coverage. Added `IGNORE_FORCED_SUBTITLES` (default `True`) to control this behaviour.

11 Apr 2026: Fixed subtitle timing on files with audio stream offsets (common in Amazon WEB-DL). Whisper ignores silence padding, causing subtitles to be early by the offset amount. Subgen now detects this via ffprobe and compensates automatically when the source video file is accessible. See [Audio Start-Time Offset Fix](#-audio-start-time-offset-fix) for details.

27 Mar 2026: Potentially added ROCm support for AMD GPU/APUs. I don't have anything to test it, so a fair chance it doesn't work at all.  I'm unsure if it will work with AMD APUs.  Image is: `mccloud/subgen:amd`.  It's pretty large right now at ~10gb. In theory, it should see your AMD card the same way it sees any other cuda device. Some light research shows ROCm only 'officially' supports higher end consumer cards and datacenter cards. `HSA_OVERRIDE_GFX_VERSION` can be set to 'trick' your old cards (and maybe APUs) to work, but you'll have to do your own research/googling. 

17 Mar 2026: Added `WEBHOOK_URL_COMPLETED`. When a task finishes, Subgen will send a POST request with a JSON structure.

4 Mar 2026: Reformmated the readme and spend an hour with Gemini trying to format it and clean it up and it essentially only gave me icons for headers.  

Feb 2026: Contributor helped cut the GPU container size in half. Added `ASR_TIMEOUT` as environment variable to timeout ASR endpoint transcriptions after X seconds.

31 Jan 2026: Added the ability to run the container 'rootless', accepts `PUID` and `PGID` as environment variables and _should_ take `user` at a container level (Podman), let me know!.

13 Jan 2026: Probably fixed the runaway memory problems for CPU only. Added `MODEL_CLEANUP_DELAY` which will wait X seconds before purging the model to clear up (V)RAM. This mostly helps with Bazarr or when concurrent transcriptions is 1. Rewrote ASR (Bazarr) queuing so it should respect queing and follow concurrent transcriptions. Also fixed the error when too many Bazarr or ASR requests would start to fail.  

26 Aug 2025: Renamed environment variables to make them slightly easier to understand. Currently maintains backwards compatibility. See https://github.com/McCloudS/subgen/pull/229

12 Aug 2025: Added distil-large-v3.5

7 Feb 2025: Fixed (V)RAM clearing, added PLEX_QUEUE_SEASON, other extraneous fixes or refactorting.  

23 Dec 2025: Added PLEX_QUEUE_NEXT_EPISODE and PLEX_QUEUE_SERIES. Will automatically start generating subtitles for the next episode in your series, or queue the whole series.  

4 Dec 2025: Added more ENV settings: DETECT_LANGUAGE_OFFSET, PREFERRED_AUDIO_LANGUAGES, SKIP_IF_AUDIO_TRACK_IS, ONLY_SKIP_IF_SUBGEN_SUBTITLE, SKIP_UNKNOWN_LANGUAGE, SKIP_IF_LANGUAGE_IS_NOT_SET_BUT_SUBTITLES_EXIST, SHOULD_WHISPER_DETECT_AUDIO_LANGUAGE

30 Nov 2024: Signifcant refactoring and handling by Muisje. Added language code class for more robustness and flexibility and ability to separate audio tracks to make sure you get the one you want. New ENV Variables: SUBTITLE_LANGUAGE_NAMING_TYPE, SKIP_IF_AUDIO_TRACK_IS, PREFERRED_AUDIO_LANGUAGE, SKIP_IF_TO_TRANSCRIBE_SUB_ALREADY_EXIST
There will be some minor hiccups, so please identify them as we work through this major overhaul.

22 Nov 2024: Updated to support large-v3-turbo

30 Sept 2024: Removed webui

5 Sept 2024: Fixed Emby response to a test message/notification. Clarified Emby/Plex/Jellyfin instructions for paths.

14 Aug 2024: Cleaned up usage of kwargs across the board a bit. Added ability for /asr to encode or not, so you don't need to worry about what files/formats you upload.

3 Aug 2024: Added SUBGEN_KWARGS environment variable which allows you to override the model.transcribe with most options you'd like from faster-whisper. This won't be exposed via the webui, it's best to set directly.

21 Apr 2024: Fixed queuing with thanks to https://github.com/xhzhu0628 @ https://github.com/McCloudS/subgen/pull/85. Bazarr intentionally doesn't follow `CONCURRENT_TRANSCRIPTIONS` because it needs a time sensitive response.

31 Mar 2024: Removed `/subsync` endpoint and general refactoring. Open an issue if you were using it!

22 Mar 2024: Added LRC capability via see: `LRC_FOR_AUDIO_FILES | True | Will generate LRC (instead of SRT) files for filetypes: '.mp3', '.flac', '.wav', '.alac', '.ape', '.ogg', '.wma', '.m4a', '.m4b', '.aac', '.aiff'`

21 Mar 2024: Added a 'wizard' into the launcher that will help standalone users get common Bazarr variables configured. See below in Launcher section. Removed 'Transformers' as an option. While I usually don't like to remove features, I don't think anyone is using this and the results are wildly unpredictable and often cause out of memory errors. Added two new environment variables called `USE_MODEL_PROMPT` and `CUSTOM_MODEL_PROMPT`. If `USE_MODEL_PROMPT` is `True` it will use `CUSTOM_MODEL_PROMPT` if set, otherwise will default to using the pre-configured language pairings. These pre-configurated translations are geared towards fixing some audio that may not have punctionation. We can prompt it to try to force the use of punctuation during transcription.

19 Mar 2024: Added a `MONITOR` environment variable. Will 'watch' or 'monitor' your `TRANSCRIBE_FOLDERS` for changes and run on them. Useful if you just want to paste files into a folder and get subtitles.   

5 Mar 2024: Cleaned up logging. Added timestamps option (if Debug = True, timestamps will print in logs).

4 Mar 2024: Updated Dockerfile CUDA to 12.2.2 (From CTranslate2). Added endpoint `/status` to return Subgen version. Can also use distil models now! See variables below!

29 Feb 2024: Changed default port to align with whisper-asr and deconflict other consumers of the previous port.

11 Feb 2024: Added a 'launcher.py' file for Docker to prevent huge image downloads. Now set UPDATE to True if you want pull the latest version, otherwise it will default to what was in the image on build. Docker builds will still be auto-built on any commit. If you don't want to use the auto-update function, no action is needed on your part and continue to update docker images as before. Fixed bug where detect-langauge could return an empty result. Reduced useless debug output that was spamming logs and defaulted DEBUG to True. Added APPEND, which will add a transcribed watermark at the end of a subtitle.

10 Feb 2024: Added some features from JaiZed's branch such as skipping if SDH subtitles are detected, functions updated to also be able to transcribe audio files, allow individual files to be manually transcribed, and a better implementation of forceLanguage. Added `/batch` endpoint (Thanks JaiZed). Allows you to navigate in a browser to http://subgen_ip:9000/docs and call the batch endpoint which can take a file or a folder to manually transcribe files. Added CLEAR_VRAM_ON_COMPLETE, HF_TRANSFORMERS, HF_BATCH_SIZE. Hugging Face Transformers boast '9x increase', but my limited testing shows it's comparable to faster-whisper or slightly slower. I also have an older 8gb GPU. Simplest way to persist HF Transformer models is to set "HF_HUB_CACHE" and set it to "/subgen/models" for Docker (assuming you have the matching volume).

8 Feb 2024: Added FORCE_DETECTED_LANGUAGE_TO to force a wrongly detected language. Fixed asr to actually use the language passed to it.  

5 Feb 2024: General housekeeping, minor tweaks on the TRANSCRIBE_FOLDERS function.

28 Jan 2024: Fixed issue with ffmpeg python module not importing correctly. Removed separate GPU/CPU containers. Also removed the script from installing packages, which should help with odd updates I can't control (from other packages/modules). The image is a couple gigabytes larger, but allows easier maintenance.  

19 Dec 2023: Added the ability for Plex and Jellyfin to automatically update metadata so the subtitles shows up properly on playback. (See https://github.com/McCloudS/subgen/pull/33 from Rikiar73574)  

31 Oct 2023: Added Bazarr support via Whipser provider.

25 Oct 2023: Added Emby (IE http://192.168.1.111:9000/emby) support and TRANSCRIBE_FOLDERS, which will recurse through the provided folders and generate subtitles. It's geared towards attempting to transcribe existing media without using a webhook.

23 Oct 2023: There are now two docker images, ones for CPU (it's smaller): mccloud/subgen:latest, mccloud/subgen:cpu, the other is for cuda/GPU: mccloud/subgen:cuda. I also added Jellyfin support and considerable cleanup in the script. I also renamed the webhooks, so they will require new configuration/updates on your end. Instead of /webhook they are now /plex, /tautulli, and /jellyfin.

22 Oct 2023: The script should have backwards compability with previous envirionment settings, but just to be sure, look at the new options below. If you don't want to manually edit your environment variables, just edit the script manually. While I have added GPU support, I haven't tested it yet.

19 Oct 2023: And we're back! Uses faster-whisper. Shouldn't break anything from previous settings, but adds a couple new options that aren't documented at this point in time. As of now, this is not a docker image on dockerhub. The potential intent is to move this eventually to a pure python script, primarily to simplify my efforts. Quick and dirty to meet dependencies: pip or `pip3 install flask requests faster-whisper`

2 Feb 2023: Added Tautulli webhooks back in. Didn't realize Plex webhooks was PlexPass only. See below for instructions to add it back in.

31 Jan 2023 : Rewrote the script substantially to remove Tautulli and fix some variable handling. For some reason my implementation requires the container to be in host mode. My Plex was giving "401 Unauthorized" when attempt to query from docker subnets during API calls. (**Fixed now, it can be in bridge**)
</details>

---

## 🎬 What is this?
Subgen transcribes your personal media to create subtitles (`.srt` or `.lrc`) from audio/video files. It can transcribe non-English languages to themselves, or translate foreign languages into English. 

It is designed to integrate perfectly with **Bazarr** (as a Whisper Provider), or run via webhooks triggered directly by your **Plex, Emby, Jellyfin, or Tautulli** servers whenever media is added or played. Under the hood, it uses [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (or `faster-whisper`) for AI transcription and a built-in Netflix-style subtitle segmenter for clean, readable output. CPU, NVIDIA (CUDA), and Intel or AMD GPUs (Vulkan) are supported.

## 🤔 Why?
Some shows just won't have subtitles available, or embedded H265 subtitles might be wildly out of sync. This gap-fills everything else by generating highly accurate subtitles locally on your own hardware. 

---

<a id="mermeow"></a>
## ☁️ No GPU? Try mermeow
Don't have the hardware to run Whisper yourself, or don't want another container to keep running? [mermeow](https://mermeow.com) is a hosted Bazarr Whisper provider I run, built on Subgen's subtitle pipeline: the same line splitting, Netflix-style pacing and hallucination filtering you get here.

* **Nothing to install:** paste your personal mermeow URL into Bazarr's Whisper provider and you're done.
* **Fast:** Whisper large-v3-turbo runs in the cloud. An hour of audio is usually transcribed in about 20 seconds; most of the wait is Bazarr extracting and uploading the audio.
* **Try it free:** sign in with GitHub and get 5 free hours (GitHub accounts older than 30 days).
* **Then pay for what you need:** monthly plans from $3 (36 hours a month) or one-time packs that never expire, both through GitHub Sponsors. Big backlog? A one-time pack is unlocked all at once.
* **Supports Subgen:** every sponsorship helps fund the time I put into this project.
* **Same Bazarr setup:** the same Whisper provider settings as Subgen, with your mermeow URL as the endpoint, so switching between the two is just changing that one field.
* **Translate into any language:** Whisper only translates into English. With Bazarr's OpenAI-compatible translator (Settings → Providers → Translating), mermeow also translates subtitles into Spanish, German, Japanese, Korean and other languages: paste the same mermeow URL as the API base URL. It comes with any plan or one-time pack and is charged at 0.6 seconds of your time per line, about 6 minutes for a typical episode. In my tests it beat Google Translate, most clearly in Chinese, Japanese and Korean.

You can also [generate SRT or VTT in your browser](https://mermeow.com/transcribe).
Select a local file and audio track, review the audio size and duration, then confirm the upload.
For a backlog, enter the movie and episode totals from Bazarr's Wanted pages in the
[manual calculator](https://mermeow.com/#library). Adjust runtimes and choose one-time or monthly.
The quote includes volume bonuses. Enter the amount on GitHub Sponsors with the same GitHub account.
No Bazarr API key is required.

### Optional mermeow routing for self-hosted Subgen

By default, transcription stays local. To allow paid cloud processing, create a dedicated provider URL
in your [mermeow account](https://mermeow.com/account), preferably with its own hour limit. Store the
URL privately and set these variables on the Subgen service. Restart after changing them.

```yaml
environment:
  MERMEOW_MODE: fallback
  MERMEOW_URL: ${MERMEOW_URL}
  MERMEOW_MAX_HOURS_PER_MONTH: "20"
  MERMEOW_QUEUE_THRESHOLD: "10"
  MERMEOW_MAX_WAIT_MINUTES: "15"
  MERMEOW_USAGE_DB: /models/mermeow-usage.sqlite3
```

Use a persistent, writable local volume for the database. The default path is under MODEL_PATH.
Keep the URL out of source control and screenshots. Anyone with the URL can spend its hours.
Only enable routing if you consent to sending audio for eligible files and API requests to mermeow.
Restrict who can submit jobs. Subgen sends mono 16 kHz PCM with the task and language, using a generic filename.
Local subtitle writing, naming and media server refresh still run on your machine.

| MERMEOW_MODE | When Subgen uses mermeow |
|---|---|
| disabled | Never, even with a URL configured. This is the default. |
| fallback | A local model load or inference raises an error. This includes a translation the local model can't do (`large-v3-turbo` and `distil-*`), so each of those is sent to mermeow; set `TRANSCRIBE_OR_TRANSLATE=transcribe_only` to refuse translations instead. Silence and subtitle write errors do not trigger a paid request. |
| overflow | At worker pickup, at least 10 other jobs are waiting, or this job waited 15 minutes. Set the wait to 0 to disable the timer. |
| playback | Prioritize a newly queued playback item from Plex, Jellyfin, Emby or Tautulli. Enable playback processing in your webhook settings. Added items and future episodes stay local. |
| cloud | Try hosted transcription first for file and ASR jobs. Local language detection, if enabled, still uses the local model. |

Choose one mode. Routing uses the existing workers. It does not preempt running work or duplicate an
already queued file. In cloud-first modes, unavailable service, insufficient credits or a local cap send
the job to the local backend. Keep a working local backend installed. In fallback mode the original local
error is reported if the cloud attempt fails too.

The local cap defaults to 20 audio hours per UTC calendar month. Zero disables spending.
Subgen reserves duration rounded up to whole seconds before sending. Failed and timed-out attempts still
count toward this conservative local limit, even when the provider charges nothing. Identical audio, task
and language are submitted at most once per month per ledger. A repeat uses local processing.
The ledger keeps monthly audio fingerprints and seconds, without audio or URLs. Removing it resets local
accounting. Separate installations have separate limits. Actual charges and remaining credit are shown
in your mermeow account. A missing or unwritable ledger prevents cloud submission.

---

## ⚡ Quick Start: Bazarr (The Bare Minimum)
If you just want to plug Subgen into Bazarr and get going, here is the absolute minimum you need to configure in your Subgen Docker container. **No path mapping or media mounts are needed!**

> Rather not run anything at all? Skip step 1: sign in at [mermeow.com](https://mermeow.com) and use your mermeow URL as the endpoint in step 2. Steps 2 and 3 are the same.

**1. Set your Environment Variables in Subgen:**
* Pick the image for your hardware (see [Docker](#1-docker-recommended)) and give the container the GPU: `--gpus all` for NVIDIA, `--device /dev/dri` for Intel or AMD. whisper.cpp uses the GPU automatically. (`TRANSCRIBE_DEVICE=cuda` is only needed for faster-whisper.)
* `WHISPER_MODEL`: Default is `medium` (`medium-q8_0` in the `cpu` image). `large-v3-turbo` is faster and more accurate on any GPU; its quantized version `large-v3-turbo-q5_0` needs about 1 GB of video memory.
* **On CPU, use a `q8_0` model.** CPUs run 8-bit math natively, so `q8_0` is faster than both the full 16-bit model and `q5_0` (which has to be unpacked first), and practically as accurate as the full model. On a 6-core i5-8600K, a 22-minute episode took 8m42s with `large-v3-turbo-q8_0`, 11m00s with `large-v3-turbo-q5_0` and 11m43s with `large-v3-turbo`; `small.en-q8_0` took 3m25s. `q5_0` is mainly worth it when GPU memory is tight. Older Intel iGPUs (UHD 6xx and earlier) are much slower than the CPU with Vulkan (21m19s for `large-v3-turbo` on that i5's UHD 630), but they leave the CPU almost idle, so the `vulkan` image can still be the better choice when the server's CPU is busy with other work and speed doesn't matter. The `cpu` image is faster when the cores are free. **Note:** `large-v3-turbo` only supports transcription. If you need translation (e.g. `TRANSCRIBE_OR_TRANSLATE=translate`), use `large-v3` instead.
* `CONCURRENT_TRANSCRIPTIONS`: Default is `2`. Each concurrent job holds its own copy of the model with whisper.cpp; see [Speed, memory and concurrent transcriptions](#-speed-memory-and-concurrent-transcriptions).

**2. Configure Bazarr:**
* In Bazarr, go to **Settings > Whisper Provider**.
* Select **Whisper** as the provider.
* Set the **Docker Endpoint** to your Subgen IP and port: `http://<your-ip>:9000` *(Note: Do not use `127.0.0.1` if Bazarr is also in a Docker container).*
* Save! Subgen will now act as an invisible, self-hosted API for Bazarr's transcription requests.

**3. Disable Auto-Sync for Subgen subtitles (important):**
Subgen already produces accurately timed subtitles. If you have Bazarr's **Automatic Subtitles Audio Synchronization** enabled, you must exclude `whisperai` from it — otherwise Bazarr will run ffsubsync on top of already-synced subtitles and degrade their quality.
* In Bazarr, go to **Settings > Subtitles > Audio Synchronization**.
* Under **"Do not sync subtitles downloaded from those providers"**, add **`whisperai`**.

---

## 🔧 Audio Start-Time Offset Fix

Some media containers — particularly Amazon WEB-DL files — have an audio stream that starts later than the video stream (e.g., audio `start_time` of ~4 seconds). When Bazarr extracts audio from these files, it compensates by prepending silence via ffmpeg's `adelay` filter. However, Whisper's speech recognition completely ignores this digital silence, producing timestamps that are early by the offset amount (e.g., every subtitle appears ~4 seconds too early).

Subgen now automatically detects and compensates for this. When the source video file is accessible, it uses `ffprobe` to read the audio stream's `start_time` metadata, then shifts all Whisper timestamps forward by that amount after transcription.

**This fix is fully backwards compatible.** If the video file is not accessible, or has no audio offset (i.e. `start_time` is 0), behaviour is completely unchanged.

### How to enable it (Bazarr)

1. **Mount your media into the Subgen container** with the same paths that Bazarr sees. For example, if Bazarr sees TV shows at `/tv`, add a volume mount so Subgen also sees `/tv`:
   ```yaml
   volumes:
     - /path/to/your/tv:/tv
     - /path/to/your/movies:/movies
   ```

2. **Enable "Pass Video Name" in Bazarr.** Go to **Settings > Whisper Provider** and check the **Pass Video Name** option. This tells Bazarr to send the video file path alongside the audio, allowing Subgen to look up the source file and detect any audio offset.

That's it. No new environment variables are required. Files without an audio offset are unaffected.

---

## 🛠 Installation & Setup

### 1. Docker (Recommended)
The easiest way to run Subgen is via Docker. We maintain images on Docker Hub (`mccloud/subgen`), all using whisper.cpp. Tags are named by GPU backend, so pick the one your hardware needs:

| Tag | Hardware | How to pass the GPU |
|---|---|---|
| `mccloud/subgen:latest` (also `:cuda`) | NVIDIA, GTX 10xx / Tesla P4 (Pascal) and newer, CUDA 12.8 | `--gpus all` (or `--runtime=nvidia`) |
| `mccloud/subgen:vulkan` (also `:amd`) | Intel iGPU/Arc, AMD GPUs and APUs, any other Vulkan GPU (amd64 and arm64) | `--device /dev/dri` |
| `mccloud/subgen:cpu` | No GPU (amd64 and arm64) | |
| `mccloud/subgen:jetson` | NVIDIA Jetson Orin / Thor | see below |
| *(nothing to install)* | No suitable hardware, Bazarr only | [mermeow](#mermeow): hosted, paste a URL into Bazarr |

Each tag also has a version-pinned copy (e.g. `:2026.11.5-cuda`). Development builds use the same names with a `dev-` prefix (`:dev-cuda`, `:dev-vulkan`, `:dev-cpu`, `:dev-jetson`; `:dev` is `:dev-cuda`) and may be unstable.

**Crucial Note on Volume Mapping:** If you are using Plex/Emby/Jellyfin/Tautulli webhooks, **Subgen must see your media paths exactly identically to how your media server sees them.** For example, if Plex uses `/Share/media/TV:/tv`, Subgen needs that exact same volume mount. *(Note: This does not apply to Bazarr, which sends audio over HTTP).*

### 1b. NVIDIA Jetson (Orin / Thor, arm64)

`mccloud/subgen:jetson` is whisper.cpp built with CUDA for Jetson (Orin natively; newer chips such as Thor compile it on first use). Requirements: JetPack 6+ (L4T r36+) with `nvidia-container-toolkit`. Run it with `--runtime nvidia` and `PUID=0` (Jetson's GPU memory device is root-only); see `docker-compose.jetson.yml`. Check the log for `whisper.cpp is using GPU device: ...`. See [docs/JETSON.md](docs/JETSON.md) for how CUDA is wired up and why the usual `nvidia/cuda` images break on Jetson. *This image is built and tested by CI without a GPU; reports from Jetson owners are welcome.*

### 2. Standalone (Without Docker)
1. Install Python 3.11 or 3.12 and `ffmpeg`.
2. Ensure you have the proper NVIDIA drivers/CUDA toolkit installed (if using GPU).
3. Download `launcher.py` from this repository and run:
   > `python3 launcher.py -u -i -s`

   For the dev branch, add `-b dev`. The launcher installs the requirements of the branch you choose.

*(Launcher includes a wizard to help standalone users easily configure common variables).*

A standalone install transcribes with faster-whisper. To use whisper.cpp instead (for example on an AMD or Intel GPU), build or install `whisper-cli` from [whisper.cpp](https://github.com/ggml-org/whisper.cpp) and put it on your `PATH` or set `WHISPER_CLI_PATH`; subgen then picks it automatically (see `TRANSCRIBE_BACKEND`).

### 3. Unraid
Search for **subgen** in the **Apps** tab (Community Applications) and install it. That listing is maintained by catduckgnaf in [catduck's Unraid templates](https://github.com/catduckgnaf/catduck-unraid-templates), not by this project, so it may lag behind new settings; check this README for the current variables. It's kept in sync with [`subgen.xml`](subgen.xml) in this repository. When installing, use the `latest` image with `--gpus all` in **Extra Parameters** for NVIDIA; `vulkan` with `--device /dev/dri` instead for an Intel or AMD GPU; or `cpu` without `--gpus all` for no GPU.

If subgen doesn't show up in Apps, add this repository's template yourself. Open the Unraid terminal (the `>_` icon at the top right) and run:
```sh
f=/boot/config/plugins/dockerMan/templates-user/my-subgen.xml
[ -e "$f" ] && echo "You already have a subgen template ($f); rename or remove it first." || wget -qO "$f" https://raw.githubusercontent.com/McCloudS/subgen/main/subgen.xml
```
Then go to **Docker**, **Add Container**, and pick **subgen** under **User templates** in the **Template** list. (The check stops it from overwriting the settings of a subgen container you already have.) For pictures and the fully manual steps, see [this discussion thread](https://github.com/McCloudS/subgen/discussions/137).

---

## 🔌 Integrations & Webhooks Setup

Choose your preferred integration below. **Do not enable multiple webhooks for the same media events** (e.g., don't use both Tautulli and Plex webhooks for "playback start"), or you will generate duplicate subtitles!

### 🟠 Plex
Requires Plex Pass. Plex and Subgen must have identical path configurations (or use Path Mapping).
1. In Plex, go to **Settings > Webhooks**.
2. Add a new webhook pointing to your Subgen instance: `http://<your-ip>:9000/plex`
3. You will also need to generate a [Plex Token](https://support.plex.tv/articles/204059436-finding-an-authentication-token-x-plex-token/).
4. **Relevant Variables:** `PLEX_SERVER`, `PLEX_TOKEN`.

### 🔵 Jellyfin
Jellyfin and Subgen must have identical path configurations (or use Path Mapping).
1. Install the **Webhooks** plugin in Jellyfin.
2. Click **Add Generic Destination**. 
3. Name it whatever you like, and set the Webhook URL to: `http://<your-ip>:9000/jellyfin`
4. Check **Item Added**, **Playback Start**, and **Send All Properties**.
5. Click **Add Request Header**. Set Key: `Content-Type` and Value: `application/json`.
6. **Relevant Variables:** `JELLYFIN_SERVER`, `JELLYFIN_TOKEN`.

### 🟢 Emby
Emby and Subgen must have identical path configurations (or use Path Mapping). Emby responses contain full info, so no API tokens are required!
1. In Emby, create a webhook pointing to: `http://<your-ip>:9000/emby`
2. Set **Request content type** to `multipart/form-data`.
3. Configure your desired events (Usually `New Media Added`, `Start`, and `Unpause`).

### 🟣 Tautulli
Tautulli and Subgen must have identical path configurations (or use Path Mapping).
Create two separate Webhooks in Tautulli pointing to `http://<your-ip>:9000/tautulli` using the **POST** method.

**Webhook 1: Playback Start**
*   **Trigger:** Playback Start
*   **JSON Header:** `{"source": "Tautulli"}`
*   **Data (JSON):** 
    > `{"event": "played", "file": "{file}", "filename": "{filename}", "mediatype": "{media_type}"}`

**Webhook 2: Recently Added**
*   **Trigger:** Recently Added
*   **JSON Header:** `{"source": "Tautulli"}`
*   **Data (JSON):** 
    > `{"event": "added", "file": "{file}", "filename": "{filename}", "mediatype": "{media_type}"}`

---

## ⚙️ Configuration (Environment Variables)

*Note: Subgen recently standardized environment variable names (e.g., `PLEX_TOKEN`). Legacy names (e.g., `PLEXTOKEN`) are still fully supported for backwards compatibility!*

### 🧠 Core Whisper & AI Settings
| Variable | Default | Description |
|---|---|---|
| `TRANSCRIBE_DEVICE` | `cpu` | faster-whisper only (standalone installs): `cpu`, `gpu`, or `cuda`. whisper.cpp uses a GPU automatically; see `WHISPER_CPP_DEVICE`. |
| `WHISPER_MODEL` | `medium` (`medium-q8_0` in the `cpu` image) | Model to use: `tiny`, `base`, `small`, `medium`, `large-v3`, `distil-large-v3`, `large-v3-turbo`, quantized versions like `large-v3-turbo-q5_0`, etc. See [Choosing a model](#-choosing-a-model). **`large-v3-turbo` and `distil-*` do not support translation** (trained on transcription only), and requests to translate audio that isn't English are refused — use `large-v3` if `TRANSCRIBE_OR_TRANSLATE=translate`. |
| `CONCURRENT_TRANSCRIPTIONS` | `2` | Number of files to process in parallel. With whisper.cpp each one loads its own copy of the model, so memory grows with this number. See [Speed, memory and concurrent transcriptions](#-speed-memory-and-concurrent-transcriptions). |
| `WHISPER_THREADS` | *auto* / `4` | CPU threads per transcription. whisper.cpp: unset means the CPU cores are shared between `CONCURRENT_TRANSCRIPTIONS` (between 4 and 16 each, never more than the machine has cores). faster-whisper: `4`. |
| `COMPUTE_TYPE` | `auto` | faster-whisper only. Precision quantization mapping (e.g., `float16`, `int8`). See [CTranslate2 docs](https://github.com/OpenNMT/CTranslate2/blob/master/docs/quantization.md). With whisper.cpp, pick a quantized model instead (e.g. `large-v3-turbo-q5_0`). |
| `CLEAR_VRAM_ON_COMPLETE` | `True` | Do garbage collection and clear the model from VRAM when the queue is empty (after `MODEL_CLEANUP_DELAY`). With whisper.cpp this only matters with `WHISPER_CPP_SERVER=True`; otherwise each job loads and frees the model itself. |
| `MODEL_CLEANUP_DELAY` | `30` | Seconds to wait before clearing the Whisper model from memory. |
| `ASR_TIMEOUT` | `18000` | Seconds to wait before timing out a transcription request (default 5 hours). |
| `HALLUCINATION_FILTER` | `True` | Removes common Whisper hallucinations. A phrase of 3 or more words looped back to back 3 or more times keeps only its first copy, and cues that are only an invented credit ("Transcription by CastingWords", "Subtitles by the Amara.org community", "For more information, visit www.fema.org") are dropped. With whisper.cpp it also drops passages that repeat themselves (the same check OpenAI's Whisper uses), and runs Silero speech detection after transcription: a cue with no speech under it is dropped when Whisper was unsure of it or when it's a phrase Whisper typically invents ("Thank you.", "We'll be right back.", "(dramatic music)"). Confident lines are kept even where speech detection hears nothing, since it can miss shouting or singing over music. To keep the other filters but not the speech check, set `SPEECH_CHECK=False`. Short repeats such as "No! No! No!" and phrases said twice are never touched. A line really repeated 3 or more times in a row (a chant, a song chorus) keeps only one copy; set to `False` to keep everything. |
| `SPEECH_CHECK` | `True` | whisper.cpp only, part of `HALLUCINATION_FILTER`. After transcription, Silero speech detection checks the audio under each line; a line with no speech under it is dropped if Whisper was unsure of it (mean confidence under 0.60) or it's a phrase Whisper typically invents. Confident lines are always kept. It removes most text invented over music and silence, but it can also drop real, very quiet dialogue such as whispering, which Silero often misses (across 32 test titles, about 13 hours, it removed 448 lines: 381 that aren't in the real subtitles, such as "Thank you." and "you" over music, and 67 real ones, mostly short exclamations; on a whisper-heavy episode of Alone, at least 15 of its 29 removed lines were real). Set to `False` to keep those lines; loop and credit removal stay on. With `DEBUG=True` each dropped line is logged. |
| `VAD_FILTER` | `False` | Run Silero VAD before transcription to strip silence. Can reduce hallucinations on quiet segments, but may also drop dialogue. Set to `True` to enable. **faster-whisper only for now:** whisper.cpp's VAD breaks subtitle timing, so subgen ignores this setting with whisper.cpp and logs a warning. |
| `SUBGEN_KWARGS` | `{}` | faster-whisper only. JSON dict of extra kwargs passed directly to `faster-whisper`'s `model.transcribe()` (e.g. `{"beam_size": 10}`). For advanced users. |

### 🖥️ Backend & GPU (whisper.cpp)
whisper.cpp runs on NVIDIA (CUDA), AMD and Intel GPUs including integrated graphics (Vulkan), and CPU. It is what every Docker image uses, and the default whenever the `whisper-cli` binary is present.
| Variable | Default | Description |
|---|---|---|
| `TRANSCRIBE_BACKEND` | `auto` | `auto` uses whisper.cpp when `whisper-cli` is installed, otherwise faster-whisper. Force one with `whispercpp` or `faster-whisper`. The whisper.cpp images don't include faster-whisper, so asking for it there logs a warning and uses whisper.cpp. |
| `WHISPER_CPP_MODEL` | *(derived)* | Path to a GGML model file. If unset, it is derived from `WHISPER_MODEL` (e.g. `large-v3-turbo` → `ggml-large-v3-turbo.bin`) and downloaded to `MODEL_PATH`. |
| `WHISPER_CPP_REPO` | *(derived)* | Hugging Face repo to download `WHISPER_CPP_MODEL` from. |
| `WHISPER_CLI_PATH` | `whisper-cli` | Path to the `whisper-cli` binary. |
| `WHISPER_CPP_SERVER` | `True` | Run whisper.cpp through its `whisper-server`, which keeps the model loaded, instead of starting `whisper-cli` and loading the model for every job. Results are the same; each job skips the model load and GPU start-up (about 2 s per job on a Tesla P4, more than half the time for a short clip from a voice assistant on the OpenAI-compatible endpoint). With `CLEAR_VRAM_ON_COMPLETE=True` (the default) the model is unloaded after `MODEL_CLEANUP_DELAY` seconds idle; set it to `False` to load the model at startup and keep it loaded. Up to `CONCURRENT_TRANSCRIPTIONS` servers run, each holding its own copy of the model; a job that finds them all busy, or an install without `whisper-server`, uses `whisper-cli`. The log shows the progress of jobs that run on a server, not of those that use `whisper-cli`. Set `False` to always use `whisper-cli`. |
| `WHISPER_SERVER_PATH` | *(next to whisper-cli)* | Path to the `whisper-server` binary, for `WHISPER_CPP_SERVER`. The Docker images include it. |
| `WHISPER_CPP_DEVICE` | *(auto)* | whisper.cpp uses a GPU automatically when it can see one. Set a GPU index (`0`, `1`, ...) to pick one, or `cpu` to force CPU. `TRANSCRIBE_DEVICE` only applies to faster-whisper. Check the log for `whisper.cpp is using GPU device: ...`. |
| `WHISPER_CPP_VAD_MODEL` | *(auto)* | Silero VAD model for whisper.cpp, downloaded on first use (under 1 MB). Used by `HALLUCINATION_FILTER`'s speech check after transcription; whisper.cpp's own VAD stays disabled (see `VAD_FILTER`). |
| `WHISPER_CPP_DTW` | `False` | Time words with whisper.cpp's DTW alignment instead of its default estimate. Subtitles start closer to the speech, mostly after pauses filled with music or noise, where the estimate can start a line seconds early. Transcription takes longer and uses more memory, because DTW turns flash attention off. Works with the standard Whisper models and their quantized versions, recognised by file name (`ggml-<model>.bin`, `ggml-<model>-q5_0.bin`). Others, such as `distil-*` or your own `WHISPER_CPP_MODEL` under another name, keep the default timing and log a warning. |
| `COHERE_MODEL` | *(off)* | Transcribe with Cohere Transcribe 2 instead of Whisper, in the languages it knows. `auto` picks `cohere-transcribe-2` on an NVIDIA, Intel or AMD GPU and the smaller `cohere-transcribe-2-nano` on CPU and arm64; both as `q8_0`. To choose the model and quantization yourself, name it, e.g. `cohere-transcribe-2-q5_k` or `cohere-transcribe-2-nano-q4_k`, or give the path of a `.gguf` file. Needs the whisper.cpp backend. See [Cohere Transcribe](#cohere-transcribe). |
| `CRISPASR_PATH` | *(downloaded)* | Path to your own `crispasr` binary, which runs `COHERE_MODEL`. If unset, subgen uses the one on `PATH`, or downloads a pinned release to `MODEL_PATH` (Linux only). |
| `VAD_THRESHOLD` | `0.5` | Speech probability threshold for whisper.cpp VAD (currently disabled). |
| `WHISPER_VAD_CLI_PATH` | `whisper-vad-speech-segments` | Path to the `whisper-vad-speech-segments` binary used for the speech check of `HALLUCINATION_FILTER` (`SPEECH_CHECK`). If it isn't found, the speech check is skipped. The Docker images include it. |
| `GGML_BACKEND` | *(set by the image)* | Not for you to set. The Docker image sets it to the whisper.cpp build it contains (`vulkan`, `cuda` or `cpu`). With `cpu` the default `WHISPER_MODEL` is `medium-q8_0` instead of `medium`, the log reports the CPU-only image instead of warning that no GPU was found, and `COHERE_MODEL=auto` picks the smaller `cohere-transcribe-2-nano`. |

### ⚡ Processing Triggers & Queuing
*(Not relevant for Bazarr users)*
| Variable | Default | Description |
|---|---|---|
| `PROCESS_ADDED_MEDIA` | `True` | Generate subs for newly added media (when triggered by webhook). |
| `PROCESS_MEDIA_ON_PLAY` | `True` | Generate subs for media when it is played (when triggered by webhook). |
| `TRANSCRIBE_FOLDERS` | `''` | Pipe-separated list (e.g., `/tv&#124;/movies`) to recurse through and queue existing media. |
| `MONITOR` | `False` | Actively watches `TRANSCRIBE_FOLDERS` in real-time for newly pasted files. |
| `SKIP_STARTUP_SCAN` | `False` | Skips the startup scan of `TRANSCRIBE_FOLDERS` entirely. Subgen will still watch for new files if `MONITOR` is enabled, but won't iterate existing files on start. Useful if your library is already subtitled and you only want to catch newly added files. |
| `WATCH_MODE` | `auto` | `auto` uses filesystem events only on known local filesystems (ext2/3/4, XFS, Btrfs, ZFS, F2FS, JFS, ReiserFS, bcachefs, tmpfs). It polls network shares, FUSE (including Unraid `/mnt/user`), Docker Desktop mounts, and unknown filesystems. A root with a non-local submount or a symlinked folder also polls, since events don't follow symlinks (a symlinked folder created after the watch starts isn't covered in `events` mode). It also polls a folder with too many subfolders for the inotify watch limit (over half of `fs.inotify.max_user_watches`, shared by all event-watched roots). If a tree grows past the limit while Subgen runs, Subgen switches it to polling and reports the files already in the folders that couldn't be watched; it goes back to events after a restart only if the limit allows. `events` forces the platform's native observer and `poll` always polls. Polling checks folders, not files: each check lists one folder and compares it with the last listing. A folder that just changed is checked again after a second; a quiet one waits longer each time, up to 30 seconds (longer on trees with more than 1,500 folders, to stay within 50 folder checks a second per tree). So polling doesn't see a file rewritten in place under the same name, or a file that grows again after it was queued; give a writer that pauses longer than `WATCH_SETTLE_SECONDS` a temporary name until it finishes. If the event watch fails to start, including when an inotify limit is reached, Subgen logs a warning and polls that folder. |
| `WATCH_SETTLE_SECONDS` | `15` | How long a new or changed media file must stop growing before the watcher queues it; raise it for slow network shares. A file that the program writing it still has locked (Windows does this while it copies to a Samba share) waits another window. Invalid or non-positive values log a warning and use the default. |
| `QUEUE_FILE` | `MODEL_PATH/subgen_queue.json` | Where queued file jobs (folder scans and Plex, Jellyfin, Emby and Tautulli webhooks) are saved, so they resume after a restart. Writes are coalesced for about one second, so a crash can lose jobs added during that interval; folder jobs return on the next scan, but webhook jobs may not. Uploads from Bazarr aren't saved; Bazarr retries those itself. Plex and Jellyfin tokens aren't saved either; restored jobs use the current `PLEX_TOKEN` and `JELLYFIN_TOKEN`. Set to an empty value to keep the queue in memory only. `/status` shows totals since start under `queue`: `admitted` (jobs queued), `joined` (requests for a file or upload already queued or running, which share that job), `completed` (jobs finished, including failed ones), `saves` and `save_failures` (queue file writes; a failed write is retried every second, and each try counts). |
| `QUEUE_NEXT_EPISODE` | `False` | Auto-queues the *next* episode when Plex or Jellyfin triggers Subgen. Previously `PLEX_QUEUE_NEXT_EPISODE`, which still works. |
| `QUEUE_SEASON` | `False` | Auto-queues the *entire remaining season* when Plex or Jellyfin triggers Subgen. Takes precedence over `QUEUE_SERIES`. Previously `PLEX_QUEUE_SEASON`, which still works. |
| `QUEUE_SERIES` | `False` | Auto-queues the *entire remaining series* when Plex or Jellyfin triggers Subgen. Previously `PLEX_QUEUE_SERIES`, which still works. |
| `WEBHOOK_URL_COMPLETED` | `''` | Sends a POST to the `WEBHOOK_URL_COMPLETED` URL with a JSON containing: <br><code>{<br>&nbsp;&nbsp;"event": "transcribed",<br>&nbsp;&nbsp;"file": "/absolute/path/to/video.mkv",<br>&nbsp;&nbsp;"subtitle": "/absolute/path/to/video.en.srt",<br>&nbsp;&nbsp;"language": "en"<br>}</code><br>It will not fire on skips, `/asr` or `/detect-language`. |

### ⏭️ Skip Logic & Audio Targeting
*Prevent Subgen from wasting time on files that don't need subtitles.*

The checks run in this order, and the first one that matches skips the file: (1) an existing `.lrc` for an audio file, (2) unknown audio language, (3) audio languages (`LIMIT_TO_PREFERRED_AUDIO_LANGUAGE`, then `SKIP_IF_AUDIO_LANGUAGES`), (4) existing target-language subtitles, (5) embedded subtitles (`SKIP_IF_INTERNAL_SUBTITLES_LANGUAGE`, then `SKIP_SUBTITLE_LANGUAGES`), (6) an external subtitle named by `SUBTITLE_LANGUAGE_NAME`.

**Directory skip marker:** Place an empty `.subgen_skip` file in any directory to tell Subgen to skip that directory and all of its subdirectories — both during the startup scan and when watching for new files. Useful for completed shows or any section of your library that will never need new subtitles.
```bash
touch "/tv/The Simpsons/.subgen_skip"   # skips all seasons
touch "/tv/Some Show/Season 1/.subgen_skip"  # skips just that season
```

| Variable | Default | Description |
|---|---|---|
| `SKIP_IF_TARGET_SUBTITLES_EXIST` | `True` | Skips if a subtitle in the target language already exists, embedded or as a file next to the video (or one folder level down, e.g. `Subs/`). The target is the audio language Subgen would transcribe, or English when `TRANSCRIBE_OR_TRANSLATE=translate`. An external file counts if its name is the video's name followed by a language code (`Movie.en.srt`). It also skips if the `SUBTITLE_LANGUAGE_NAME` file or the exact file Subgen would write already exists. When the audio language is unknown, any external subtitle file for the video counts, but an embedded stream counts only if it has a language tag that Subgen doesn't recognise (a stream tagged with a real language such as English doesn't match, and neither does one with no tag). This general check is not made if `SUBTITLE_LANGUAGE_NAME` is set to a valid language. With `SKIP_ONLY_SUBGEN_SUBTITLES` only external files with `subgen` in the name count, and embedded tracks don't. While this setting is `True`, the existing-subtitle checks (an `.lrc` file for an audio file, and this one) also run again just before a queued job is transcribed, so a subtitle written while the job waited in the queue stops it. The other skip settings are not rechecked. A job that an upload is waiting on is not rechecked. |
| `SKIP_IF_EXTERNAL_SUBTITLES_EXIST`| `False` | Skips if an external subtitle file in the `SUBTITLE_LANGUAGE_NAME` language exists next to the video (or one folder level down). Does nothing unless `SUBTITLE_LANGUAGE_NAME` is set to a valid language. Embedded tracks don't count. It only adds something when `SKIP_IF_TARGET_SUBTITLES_EXIST` is `False`, since that setting already makes the same check. Honors `SKIP_ONLY_SUBGEN_SUBTITLES`. |
| `SKIP_IF_INTERNAL_SUBTITLES_LANGUAGE`| `''` | Language code (e.g. `eng`). Skips if the file has an embedded subtitle stream in this language. Empty means the check is off. Forced streams are ignored when `IGNORE_FORCED_SUBTITLES` is `True`. |
| `SKIP_SUBTITLE_LANGUAGES` | `''` | Pipe-separated list (e.g., `eng\|spa`). Skips if any embedded subtitle stream is in one of these languages. This looks at subtitle streams, not audio. Forced streams are ignored when `IGNORE_FORCED_SUBTITLES` is `True`. |
| `SKIP_IF_AUDIO_LANGUAGES` | `''` | Pipe-separated list (ISO 639-2). Skips if any audio track is tagged with one of these languages. |
| `PREFERRED_AUDIO_LANGUAGES` | `eng` | Pipe-separated list, in order of preference. Sets the language Subgen transcribes, unless the request forces a language or `FORCE_DETECTED_LANGUAGE_TO` is set, which take precedence: the first language in the list that has an audio track. If none match, the default audio track's language is used. See also `LIMIT_TO_PREFERRED_AUDIO_LANGUAGE`. |
| `LIMIT_TO_PREFERRED_AUDIO_LANGUAGE`| `False` | If `True`, skips files with no audio track tagged with a language from `PREFERRED_AUDIO_LANGUAGES`. Untagged tracks don't match. |
| `FORCE_DETECTED_LANGUAGE_TO` | `''` | Force model to this 2-letter language code if it keeps incorrectly detecting audio. |
| `DETECT_LANGUAGE_LENGTH` | `30` | Number of seconds to analyze audio to determine the language. |
| `DETECT_LANGUAGE_OFFSET` | `90` | Seconds to skip before detecting language, past most opening themes (Whisper can mistake intro music for another language). Audio shorter than `DETECT_LANGUAGE_OFFSET` + `DETECT_LANGUAGE_LENGTH` uses its last `DETECT_LANGUAGE_LENGTH` seconds instead, or all of it from the start if it is shorter than that. Set `0` to detect from the very start. |
| `SHOULD_WHISPER_DETECT_AUDIO_LANGUAGE` | `False` | If the audio language can't be worked out from the file's metadata, queue a Whisper language detection first. It runs after the skip checks above. |
| `SKIP_UNKNOWN_LANGUAGE` | `False` | Skips if the audio language can't be worked out from the file's metadata: no `FORCE_DETECTED_LANGUAGE_TO`, no audio track in `PREFERRED_AUDIO_LANGUAGES`, and no language tag on the default audio track. This check runs before Whisper's own detection (`SHOULD_WHISPER_DETECT_AUDIO_LANGUAGE`), so those files are skipped without ever being detected. Has no effect with `TRANSCRIBE_OR_TRANSLATE=translate`, where the target is always English. |
| `SKIP_ONLY_SUBGEN_SUBTITLES` | `False` | Makes the existing-subtitle checks (`SKIP_IF_TARGET_SUBTITLES_EXIST`, `SKIP_IF_EXTERNAL_SUBTITLES_EXIST`) count only external files with `subgen` as one of the dot-separated parts of the name (e.g. `Movie.subgen.medium.en.srt`). Embedded tracks then don't count for those checks. It doesn't affect `SKIP_IF_INTERNAL_SUBTITLES_LANGUAGE` or `SKIP_SUBTITLE_LANGUAGES`. One exception: `SKIP_IF_TARGET_SUBTITLES_EXIST` also skips if the exact file Subgen would write already exists, whatever its name. With `SHOW_IN_SUBNAME_SUBGEN=False` that file has no `subgen` in its name and still causes a skip. |
| `SKIP_NO_SPEECH_FILES` | `True` | Skip a file where an earlier run found no speech, so a restart doesn't transcribe it again. A record only applies to the same file (size and modified time) run by the same engine (whisper.cpp or faster-whisper) with the same settings (`VAD_FILTER`, `VAD_THRESHOLD`, `SUBGEN_KWARGS`, `COMPUTE_TYPE`, `HALLUCINATION_FILTER`, `SPEECH_CHECK` and similar), the same task (transcribe or translate), language and audio track, and for a file without a language tag the same language detection settings. **Changing the model does not affect a record**, so trying a new model doesn't queue these files again. It is never used, and nothing is recorded, when `COHERE_MODEL` may handle the job (it can fall back to Whisper), while `MERMEOW_MODE` is anything but `disabled`, for results from a remote service, when language detection failed, or when the audio track that was transcribed isn't the one the record is keyed on (for example a track that couldn't be extracted). No speech means the engine returned no text, or, with whisper.cpp, that every line it returned was over silent audio (Whisper often invents "Thank you." over silence) and was removed. With whisper.cpp and `SPEECH_CHECK` on, a file is also remembered when every line was removed and Silero speech detection heard no speech anywhere in the audio track, which is usually music or other sound with no voice; the skip log says "no voice was heard". Any other file where every line was removed, for example a single faint voice that Silero did hear, is not remembered, and is tried again. The record is kept in the `PROBE_CACHE_PATH` file; with `PROBE_CACHE_PATH=none`, or when the cache can't use sqlite, it lasts only until the container stops. A subtitle Subgen writes later removes the record. **To retry one file**, change its modified time (`touch "file"`), which keeps the content; the next scan or `/batch` queues it. **To retry all of them**, for example with a new model, either run once with `SKIP_NO_SPEECH_FILES=False` (files that are still silent keep their record, and files that now produce a subtitle lose it), or delete the records: stop Subgen and run `sqlite3 "/path/to/subgen_probe_cache.db" "DELETE FROM no_speech; DELETE FROM no_voice"` (or `sqlite3 "/path/to/subgen_probe_cache.db" "DELETE FROM no_voice"` for only the files where no voice was heard), using the file `PROBE_CACHE_PATH` points to (by default `subgen_probe_cache.db` in `MODEL_PATH`), or delete the cache file, which only holds rebuildable probe data and these records. With the setting `False`, nothing is recorded or checked. |
| `SKIP_IF_NO_LANGUAGE_BUT_SUBTITLES_EXIST`| `False` | If the audio language can't be worked out from the file's metadata (see `SKIP_UNKNOWN_LANGUAGE`), skips when the file has any embedded subtitle stream, in any language. External subtitle files don't count. Forced streams are ignored when `IGNORE_FORCED_SUBTITLES` is `True`. Has no effect with `TRANSCRIBE_OR_TRANSLATE=translate`. |
| `IGNORE_FORCED_SUBTITLES` | `True` | When `True`, forced subtitles are not counted by the skip checks that look at existing subtitles: forced embedded streams, and external files with `forced` in the name (`Movie.en.forced.srt`). A file whose only matching subtitles are forced is treated as having no coverage and is transcribed normally. Set to `False` to count forced subtitles as full coverage (old behaviour). |
| `PROBE_CACHE_PATH` | `MODEL_PATH/subgen_probe_cache.db` | Path to a sqlite file that caches raw stream facts (codecs, language tags, forced/default flags) per media file, keyed by path, size and mtime, so restarts don't re-probe unchanged files over slow mounts. An in-memory cache is always used, and skip decisions are never cached. Set to `none` to keep it in memory only. If MODEL_PATH is on a network filesystem (NFS, SMB/CIFS, sshfs, ...) or Unraid's `/mnt/user` FUSE layer, the default falls back to memory only and logs it. On Unraid, an exclusive appdata share or a pool path such as `/mnt/cache/appdata` keeps the cache on disk. An explicit path should be on local disk, because sqlite is not reliable on those filesystems. If several subgen instances share one models folder, give each its own file. |
| `PROBE_WORKERS` | `min(4, usable CPUs)` | Threads that run ffprobe ahead of the startup scan (`TRANSCRIBE_FOLDERS`, `/batch`) so the sequential skip checks find each file's probe result already cached. Before reading the next folder, the scan looks ahead at most 8 files per worker; a folder's files are always submitted together. `1` or `0` disables prefetching. With `MONITOR=True` it is also how many files the watcher checks at once when several finish copying together (at least one). Lower it on slow spinning disks or network mounts if scans contend with transcription. Invalid values log a warning and use the default. Skip decisions are not affected. |

> **Not sure why a file is being skipped?** Use the [Skip Logic Calculator](https://htmlpreview.github.io/?https://github.com/McCloudS/subgen/blob/main/docs/skip-logic-calculator.html) — configure your settings, describe what subtitle files and streams exist, and it shows exactly what triggered the skip.

**How the skip checks are scoped** (in the order they run):

| # | Check | What it looks at | Enabled by |
|---|---|---|---|
| 1 | Existing LRC | `<name>.lrc` next to an audio file | `LRC_FOR_AUDIO_FILES` |
| 2 | Unknown audio language | no language tag on any audio track | `SKIP_UNKNOWN_LANGUAGE`, `SKIP_IF_NO_LANGUAGE_BUT_SUBTITLES_EXIST` |
| 3 | Audio track targeting | audio track languages | `LIMIT_TO_PREFERRED_AUDIO_LANGUAGE`, `SKIP_IF_AUDIO_LANGUAGES` |
| 4 | Target subtitle exists | embedded tracks, sidecars in the media folder and one level below, and the exact planned output path | `SKIP_IF_TARGET_SUBTITLES_EXIST` |
| 5 | Embedded subtitle language | subtitle streams inside the container | `SKIP_IF_INTERNAL_SUBTITLES_LANGUAGE`, `SKIP_SUBTITLE_LANGUAGES` |
| 6 | Named external subtitle | sidecars matching `SUBTITLE_LANGUAGE_NAME` | `SKIP_IF_EXTERNAL_SUBTITLES_EXIST` |
| 7 | No speech (or no voice) found before | a record of an earlier run for the same file (size, modified time), engine and settings (not the model), task, language and audio track | `SKIP_NO_SPEECH_FILES` |

`SKIP_ONLY_SUBGEN_SUBTITLES` narrows checks 4 and 6 to sidecar names containing `subgen` and turns off embedded coverage. `IGNORE_FORCED_SUBTITLES` excludes forced tracks and sidecars from all coverage checks. Sidecar matching requires the video's stem exactly or followed by a dot, so `episode2.eng.srt` never covers `episode.mkv`.

**Restart, replay and markers:** saved file jobs are re-admitted on startup through the same rules, so a file that already has a matching subtitle is not transcribed again, and with `SKIP_IF_TARGET_SUBTITLES_EXIST` on, a job that waited in the queue runs checks 1 and 4 again just before transcribing, so a subtitle that appeared in the meantime is honored (unless an `/asr` upload with `video_file` is waiting on the job, which always runs). `.subgen_skip` is a discovery-time filter for directory scans and the watcher; an explicit webhook, a single-file `/batch` request, or a restored job is honored.

### 📝 Subtitle Formatting & Preferences
| Variable | Default | Description |
|---|---|---|
| `TRANSCRIBE_OR_TRANSLATE` | `transcribe` | `transcribe` (matches input language) or `translate` (outputs English), for webhooks and folder scans. Bazarr and other API clients choose for themselves: Bazarr asks for a translation when you want English subtitles and the audio is in another language. Set to `transcribe_only` to refuse those too, whatever the model; English audio is still transcribed. |
| `SUBTITLE_LANGUAGE_NAME` | *(detected language)* | Language code to put in the subtitle file name instead of the detected one (e.g. `en`). Many people set `aa` so subgen's file floats to the top of Plex's list. |
| `SUBTITLE_LANGUAGE_NAMING_TYPE`| `ISO_639_2_B` | Format to name files (`ISO_639_1`, `ISO_639_2_T`, `NAME`, `NATIVE`). |
| `LRC_FOR_AUDIO_FILES` | `True` | Generates `.lrc` instead of `.srt` if processing pure audio files (e.g., mp3, flac). |
| `MAX_LINE_LENGTH` | `42` | Maximum characters per subtitle line. Lines are balanced across two rows where possible. |
| `GAP_SPLIT_SECS` | `0.4` | Silence gap in seconds between words that forces a new subtitle card. |
| `MAX_SEGMENT_SECS` | `5.0` | Longest a single subtitle cue may stay on screen, in seconds. Longer speech is split into more cues, and a cue's end time is capped at this length after its start, including when short cues are extended for readability. This applies when cues are built from word timings. If whisper.cpp returns no word timings, the cues use whisper.cpp's own segments as they are and this cap is not applied. |
| `APPEND` | `False` | Appends a "Transcribed by whisperAI..." watermark at the very end of the `.srt`. |
| `SHOW_IN_SUBNAME_SUBGEN` | `True` | Adds `.subgen` to the output file name. |
| `SHOW_IN_SUBNAME_MODEL` | `True` | Adds the model used (e.g., `.medium`) to the output file name. |

### 📂 System, Paths & Network Settings
| Variable | Default | Description |
|---|---|---|
| `WEBHOOK_PORT` | `9000` | Port used to listen for webhooks and Bazarr requests. |
| `PUID` / `PGID` | `99` / `100` | Run container as a specific user/group (helps with file permissions). |
| `DEBUG` | `True` | Outputs extra logs, helpful for troubleshooting paths or webhook hits. |
| `RELOAD_SCRIPT_ON_CHANGE` | `False` | (Dev) Auto-reloads uvicorn if `subgen.py` is edited. |
| `UPDATE` | `False` | (Standalone) Will pull the latest `subgen.py` from repo via `launcher.py`. |
| `BRANCH` | `main` | (Standalone) Branch of the repo that `launcher.py` downloads `subgen.py` and `language_code.py` from. The `-b` option takes precedence if given. A branch other than `main` is saved as `subgen-<branch>.py`. |
| `LAUNCHER_UPDATE` | `False` | (Standalone) Makes `launcher.py` download the latest copy of itself and re-launch on start, the same as the `-l` option. |
| `USE_PATH_MAPPING` | `False` | Set to True if your media server and Subgen map their volumes differently. |
| `PATH_MAPPING_FROM` | `/tv` | Example: The media path on Plex. |
| `PATH_MAPPING_TO` | `/Volumes/TV` | Example: What Subgen natively sees that same path as. |
| `MODEL_PATH` | `./models` | Path where AI models are downloaded and stored. |

### ☁️ mermeow Routing (Optional)
Off by default. Details, setup and the meaning of each mode are in [Optional mermeow routing for self-hosted Subgen](#optional-mermeow-routing-for-self-hosted-subgen).
| Variable | Default | Description |
|---|---|---|
| `MERMEOW_MODE` | `disabled` | When to send jobs to mermeow: `disabled`, `fallback`, `overflow`, `playback` or `cloud`. |
| `MERMEOW_URL` | `''` | Your personal mermeow provider URL (`https://mermeow.com/t/sgh_...`). Anything else is rejected and the job stays local. |
| `MERMEOW_MAX_HOURS_PER_MONTH` | `20` | Local cap on audio hours sent per UTC calendar month. `0` disables spending. |
| `MERMEOW_QUEUE_THRESHOLD` | `10` | `overflow` mode: send a job when at least this many other jobs are waiting. |
| `MERMEOW_MAX_WAIT_MINUTES` | `15` | `overflow` mode: send a job that has waited this long. `0` turns the timer off. |
| `MERMEOW_USAGE_DB` | `MODEL_PATH/mermeow-usage.sqlite3` | sqlite file that records monthly usage for the cap. A missing or unwritable file prevents cloud submission. |

### 🎬 Media Server Integration (Metadata Refreshing)
*Required if you want Subgen to automatically generate Subtitles off of Webhook Events from Plex or Jellyfin or to tell Plex or Jellyfin to refresh the show's metadata so the subtitle immediately appears after generation.*
| Variable | Default | Description |
|---|---|---|
| `PLEX_SERVER` | *(None)* | Local Plex address (e.g., `http://192.168.1.100:32400`). |
| `PLEX_TOKEN` | *(None)* | Your Plex Token for API access. |
| `JELLYFIN_SERVER` | *(None)* | Local Jellyfin address (e.g., `http://192.168.1.100:8096`). |
| `JELLYFIN_TOKEN` | *(None)* | Generated API token from Jellyfin UI. |

---

## 🧩 Choosing a model

Set `WHISPER_MODEL` to one of these names. With whisper.cpp, subgen downloads the matching GGML file to `MODEL_PATH` on first use (or set `WHISPER_CPP_MODEL` to a `.bin` file of your own). Memory use is about the file size plus 0.3 to 0.5 GB per concurrent transcription; `large-v3-turbo-q5_0` measured 1.0 GB of video memory.

| `WHISPER_MODEL` | File size | Translate to English? | Notes |
|---|---|---|---|
| `large-v3-turbo` | 1.5 GB | No | Best speed/accuracy balance on a GPU. |
| `large-v3-turbo-q8_0` / `-q5_0` | 833 / 547 MB | No | Quantized turbo: about a third of the memory. `q5_0` is what the benchmarks in this README used. |
| `large-v3` | 2.9 GB | Yes | Most accurate. Use this (or a quantized version) for `TRANSCRIBE_OR_TRANSLATE=translate`. |
| `large-v3-q5_0` | 1.0 GB | Yes | Quantized `large-v3`, good for translation on smaller GPUs. |
| `large-v2`, `large-v2-q8_0`, `large-v2-q5_0`, `large-v1` | 1.0 to 2.9 GB | Yes | Older large models. |
| `distil-large-v3.5`, `distil-large-v3` | 1.4 GB | No | Distilled, English only, fast. `distil-large-v3.fp32` is a 2.9 GB full-precision version. |
| `medium` (default), `medium-q8_0`, `medium-q5_0` | 1.5 GB / 785 MB / 514 MB | Yes | Good on CPU. |
| `small`, `small-q8_0`, `small-q5_1` | 465 / 252 / 181 MB | Yes | Low-power machines. |
| `base`, `base-q8_0`, `base-q5_1` | 141 / 77 / 56 MB | Yes | Low-power hardware; less accurate. |
| `tiny`, `tiny-q8_0`, `tiny-q5_1` | 74 / 41 / 30 MB | Yes | Testing only. |

* Add `.en` for English-only versions of `medium`, `small`, `base` and `tiny` (e.g. `small.en`, `base.en-q5_1`). They are slightly better at English but can't detect or transcribe other languages.
* Quantized names (`-q5_0`, `-q8_0`, `-q5_1`) are whisper.cpp only. faster-whisper accepts the plain names (`large-v3`, `large-v3-turbo`, `distil-large-v3`, `medium`, ...) and sets precision with `COMPUTE_TYPE` instead.
* An unknown name stops subgen with an error that tells you to set `WHISPER_CPP_MODEL`.

### Cohere Transcribe

Set `COHERE_MODEL=auto` to transcribe with [Cohere Transcribe 2](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF) instead of Whisper. It knows English, French, German, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Chinese, Japanese, Korean, Vietnamese and Arabic.

Whisper still does everything else, so keep `WHISPER_MODEL` set: translation, language detection, other languages, and any file where Cohere fails.

The first 25 minutes of 33 English films and episodes on a Tesla P4, compared with each file's own subtitles:

| Model | Words wrong | Speed | Video memory | Download |
|---|---|---|---|---|
| Whisper `large-v3-turbo-q5_0` | 15.4% | 29x real time | 1.0 GB | 0.5 GB |
| `cohere-transcribe-2` | 13.3% | 47x | 3.2 GB | 2.3 GB |
| `cohere-transcribe-2-nano` | 15.0% | 88x | 1.3 GB | 0.5 GB |

* whisper.cpp can't run these models, so subgen downloads [CrispASR](https://github.com/CrispStrobe/CrispASR) (a fork of whisper.cpp) to `MODEL_PATH` on first use and checks it against a fixed SHA-256. Nothing is downloaded while `COHERE_MODEL` is empty.
* `auto`, and a name without a quantization, use `q8_0`, the one tested here. Add `-f16`, `-q6_k`, `-q5_k`, `-q5_0` or `-q4_k` to a name for another one, e.g. `COHERE_MODEL=cohere-transcribe-2-q5_k` (1.5 GB instead of 2.3 GB).
* The model stays loaded between jobs and unloads after `MODEL_CLEANUP_DELAY` seconds idle. With `CLEAR_VRAM_ON_COMPLETE=False` it loads at startup and stays loaded; Whisper then loads only when a job needs it, and still unloads when idle.
* Cohere runs one file at a time, whatever `CONCURRENT_TRANSCRIPTIONS` is: two at once took as long as one after the other, with twice the memory. Other files wait for their turn. Allow memory for one Cohere and one Whisper model, since language detection can load Whisper beside it. If Cohere runs out of memory, subgen unloads an idle Whisper and tries again.
* With `WHISPER_CPP_SERVER=False`, and for files longer than about 4.5 hours, Cohere loads for each file instead. The log doesn't show progress for Cohere jobs.
* **On integrated graphics**, Cohere works and is about three times as fast as Whisper there, but a fast CPU can beat both. On a Core Ultra 7 270K, a 5-minute clip ran at 2x real time with Whisper `large-v3-turbo-q5_0`, 6x with `cohere-transcribe-2` and 10x with Nano on the iGPU, and at 17x and 47x with the two Cohere models on 8 CPU threads. The iGPU leaves most of the CPU free; `WHISPER_CPP_DEVICE=cpu` uses the CPU instead.
* Tested on NVIDIA, Intel integrated graphics (Vulkan) and CPU. AMD uses the same Vulkan build but hasn't been tested, and neither has arm64.
* `SHOW_IN_SUBNAME_MODEL` still puts the Whisper model in the file name. `APPEND` names the model that was used.

---

## 🚀 Speed, memory and concurrent transcriptions

Subgen loads the model once per transcription slot, and `CONCURRENT_TRANSCRIPTIONS` is the number of slots. Extra files wait in the queue; they never start another copy of the model.

* **faster-whisper** loads one model and shares it between the slots.
* **whisper.cpp** runs each transcription as its own `whisper-cli` process with its own copy of the model. Loading takes under a second, but memory grows with every slot. Language detection (used by Bazarr) can briefly add one more copy.

Running two files at once is **not** twice as fast on a GPU: one transcription already keeps the GPU busy. Measured with `large-v3-turbo-q5_0`, 5-minute clips:

| Hardware | Concurrent jobs | Throughput | Memory |
|---|---|---|---|
| Tesla P4 (CUDA) | 1 | 21x real time | 1.0 GB VRAM |
| Tesla P4 (CUDA) | 2 | 24x (+15%) | 2.0 GB VRAM |
| Tesla P4 (CUDA) | 3 | 25x (+19%) | 3.0 GB VRAM |
| 24-core CPU | 1 job, 4 threads | 2.5x | 0.8 GB RAM |
| 24-core CPU | 1 job, 16 threads | 6.0x | 0.8 GB RAM |
| 24-core CPU | 2 jobs, 8 threads each | 6.6x | 1.6 GB RAM |

**Recommendations**
* **GPU:** `CONCURRENT_TRANSCRIPTIONS=1` gives nearly the same throughput with half the memory. Use `2` if you have spare video memory and want a Bazarr request to start while a webhook job is still running (Bazarr requests already jump ahead of queued webhook jobs).
* **CPU:** leave `WHISPER_THREADS` unset. Subgen shares the cores between the slots, which is close to the best you can get.
* **Running out of memory:** lower `CONCURRENT_TRANSCRIPTIONS` first, then use a smaller or quantized model (`large-v3-turbo-q5_0`, `medium`). Memory per slot is roughly the model file size plus a few hundred MB.
* **CPU only and a big backlog:** at 2.5x to 6x real time, a 45-minute episode takes about 8 to 18 minutes on a CPU. That's fine for new episodes as they arrive. For a large backlog through Bazarr, [mermeow](#mermeow) does an hour of audio in about 20 seconds.

---

## 🔄 Upgrading from stable-ts

Subgen used faster-whisper with stable-ts until November 2026. That version is preserved, unsupported and without new images, on the [`legacy-stable-ts`](https://github.com/McCloudS/subgen/tree/legacy-stable-ts) branch.

**To stay on stable-ts** (no fixes or support from here on):
* **Docker:** pin the last stable-ts image instead of `:latest`: `mccloud/subgen:2026.11.2` (NVIDIA), `:2026.11.2-cpu` or `:2026.11.2-amd` (ROCm). Its code is the same as the `legacy-stable-ts` branch.
* **And set `UPDATE=False`**, or `BRANCH=legacy-stable-ts`. With `UPDATE=True` and no `BRANCH`, the launcher downloads the newest `subgen.py` from `main` into the old image, which then runs the new code on faster-whisper without stable-ts.
* **Standalone:** `python3 launcher.py -b legacy-stable-ts`.

What changes when you update:

* **Your image tag:** NVIDIA stays on `:latest` / `:cuda`. `:cpu` stays `:cpu`. AMD (`:amd`) now gets the Vulkan image: pass `/dev/dri` instead of the ROCm devices (`/dev/kfd`), and drop `HSA_OVERRIDE_GFX_VERSION` and `CT2_CUDA_ALLOCATOR`.
* **If you mapped a folder over `/subgen` itself** (the old Unraid template did) **and set `UPDATE=False`**, your old copy of `subgen.py` in that folder would run and fail, because the new images don't include stable-ts. Map the folder to `/subgen/models` instead and set `MODEL_PATH=/subgen/models` (the updated Unraid template does this), or set `UPDATE=True` once to download the new code.
* **Models are downloaded again on first start.** whisper.cpp uses GGML model files (`ggml-*.bin`), not faster-whisper's. They are derived from `WHISPER_MODEL` and saved to `MODEL_PATH`. Point `WHISPER_CPP_MODEL` at a file to use your own. Old faster-whisper model folders (`models--Systran--...` and similar) can be deleted afterwards.
* **`CUSTOM_REGROUP` and `WORD_LEVEL_HIGHLIGHT` were removed** with stable-ts. Subgen logs a warning if they are still set. Line length and cue splitting are controlled by `MAX_LINE_LENGTH` and `GAP_SPLIT_SECS`.
* **`TRANSCRIBE_DEVICE` only applies to faster-whisper.** whisper.cpp picks the GPU it can see; use `WHISPER_CPP_DEVICE` to choose one or force `cpu`.
* **Language detection skips the first 90 seconds** (`DETECT_LANGUAGE_OFFSET`, previously `0`), so opening themes no longer cause wrong languages. Short audio falls back automatically.
* **Subtitle layout changed:** two-line cues of up to 42 characters per line, at most two sentences per cue, no one-word flashes. Expect fewer, longer cues than stable-ts produced.

---

## 🌎 Supported Audio Languages (via OpenAI)
Afrikaans, Arabic, Armenian, Azerbaijani, Belarusian, Bosnian, Bulgarian, Catalan, Chinese, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, Galician, German, Greek, Hebrew, Hindi, Hungarian, Icelandic, Indonesian, Italian, Japanese, Kannada, Kazakh, Korean, Latvian, Lithuanian, Macedonian, Malay, Marathi, Maori, Nepali, Norwegian, Persian, Polish, Portuguese, Romanian, Russian, Serbian, Slovak, Slovenian, Spanish, Swahili, Swedish, Tagalog, Tamil, Thai, Turkish, Ukrainian, Urdu, Vietnamese, and Welsh.

---

## 🔗 OpenAI-Compatible API Endpoints

Subgen exposes two endpoints that match the [OpenAI Whisper API](https://platform.openai.com/docs/api-reference/audio), so it can be used as a drop-in backend for any client that targets that API (Open WebUI, Obsidian plugins, etc.).

| Endpoint | Description |
|---|---|
| `POST /v1/audio/transcriptions` | Transcribe audio to text in the source language |
| `POST /v1/audio/translations` | Transcribe and translate audio to English |

**Supported parameters:**

| Parameter | Description |
|---|---|
| `file` | Audio file (any format ffmpeg can decode) |
| `language` | Source language ISO-639-1 code (transcriptions only; auto-detected if omitted) |
| `prompt` | Optional context passed to Whisper |
| `response_format` | `json` (default), `text`, `srt`, `vtt`, `verbose_json` |
| `model` | Accepted but ignored — subgen uses its configured model |
| `temperature` | Accepted but ignored |

**Example:**
```bash
curl -X POST http://<your-ip>:9000/v1/audio/transcriptions \
  -F "file=@audio.mp3" \
  -F "response_format=json"
# {"text": "..."}
```

`verbose_json` returns segments with start/end timestamps.

**Bazarr / whisper-asr-webservice endpoint (`POST /asr`):** query parameters `task` (`transcribe` or `translate`), `language`, `output` (`srt` default, `vtt`, `txt`, `tsv`, `json`), `encode` (`false` for raw 16 kHz mono PCM, which is what Bazarr sends) and `video_file`. `POST /detect-language` returns `{"detected_language": ..., "language_code": ...}`.

---

## 🪲 Known Issues
* It uses trained AI models; there *will* occasionally be mistranslations or hallucinations, mostly over music and background noise (e.g. "Thank you.", "For more information", "Transcribed by ..."). With whisper.cpp, subgen drops cues that fall on silence and writes no subtitle for a file with no speech, and remembers that file (same size, modified time, engine and settings; changing the model doesn't affect it) so a restart doesn't queue it again; `touch` the file to retry it, see `SKIP_NO_SPEECH_FILES`. Over music it can still invent text; `HALLUCINATION_FILTER` (on by default) removes looped phrases and known invented credits, but not every invented line. When every line is removed and Silero speech detection heard no voice anywhere in the file, that file is remembered the same way.
* The queue is kept in memory: files queued but not yet transcribed when the container stops are dropped. A webhook sent again, `/batch`, or the `TRANSCRIBE_FOLDERS` scan on the next start queues them again.
* If a Bazarr request and a webhook arrive for the same file at once, subgen transcribes it once and returns the result to Bazarr, which saves the subtitle; subgen doesn't write a second copy.

## ❤️ Credits
* [whisper.cpp](https://github.com/ggml-org/whisper.cpp), the transcription engine
* Google & FFmpeg
* [faster-whisper](https://github.com/guillaumekln/faster-whisper)
* [Whisper ASR Webservice](https://github.com/ahmetoner/whisper-asr-webservice) for Bazarr HTTP webhook logic.
* Community Contributors
