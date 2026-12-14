# Imagination Studio by keys+Wasserman, powered by TensorFold

**A whole film studio on your own computer.** Plan a film the way a crew does, then make it: pictures, video with
its sound, voices, songs, sound effects and motion graphics, then an edit, a final mix and an export to your editing
program. The models run on your machine: a Windows PC (natively, no WSL), an Apple-silicon Mac or an NVIDIA DGX
Spark. Your agent can work every room of the studio with you.

![Imagination Studio](docs/screenshots/imagination-studio.webp)

**Start here:** [Install](#install) · [What you can make](#what-you-can-make) · [The rooms](#the-rooms) ·
[Change a clip you already made](#change-a-clip-you-already-made) · [New in 5.0](#new-in-50) ·
[Using Studio](#using-studio) · [Documentation](#documentation)

## Install

Pick your machine. Each installer lists what it will download, with sizes and licences, before it starts. Which
models and settings you get depends on the machine, what you install and its memory.

| Your machine | It needs | Install |
|---|---|---|
| **Windows 11 PC** with an NVIDIA RTX Spark | 128 GB for everything; smaller machines get what fits | [Windows](#windows) |
| **Mac** with Apple silicon | macOS 26+, 48 GB for pictures, 96 GB for video | [Mac](#mac) |
| **NVIDIA DGX Spark** | DGX OS, Docker, about 125 GB of free disk | [NVIDIA Linux](#nvidia-linux) |
| **Other NVIDIA GPUs** | RTX Pro 6000, RTX 5090, one to four cards | [NVIDIA Linux](#nvidia-linux) |

### Windows

Paste this into an **administrator PowerShell**:

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/Keys-Wasserman/Imagination-Studio-by-keys-Wasserman/main/oneshot-setup-rtx-spark-n1x.ps1 -OutFile "$env:TEMP\studio-setup.ps1"
powershell -ExecutionPolicy Bypass -File "$env:TEMP\studio-setup.ps1"
```

Then it is one click: open **Imagination Studio** from the Desktop or the Start menu. It runs at
**http://127.0.0.1:7870**, and a tray icon starts and stops it.
[More about Windows](#more-about-windows) · [Windows guide](docs/windows.md)

### Mac

Paste this into **Terminal** (it needs [Homebrew](https://brew.sh)):

```bash
brew install python@3.11 uv ffmpeg
git clone https://github.com/Keys-Wasserman/Imagination-Studio-by-keys-Wasserman.git
cd Imagination-Studio-by-keys-Wasserman
bash oneshot-setup.sh --app
```

Then it is one click: open **Wasserman Slate AI Studio** in Applications. Use `--image-only` for pictures without the
video installation.
[More about the Mac](#more-about-the-mac) · [Mac guide](docs/installation.md#install-and-the-one-click-app)

### NVIDIA Linux

On a **DGX Spark**, paste this into a terminal:

```bash
sudo apt install -y git ffmpeg
git clone https://github.com/Keys-Wasserman/Imagination-Studio-by-keys-Wasserman.git
cd Imagination-Studio-by-keys-Wasserman
bash oneshot-setup.sh
bash scripts/app.sh
```

The app opens at **http://127.0.0.1:7870**. Tick the optional models in the installer's list, or pass `--all` for all
of them.
[More about NVIDIA Linux](#more-about-nvidia-linux) · [Linux guide](docs/installation.md#dgx-spark-cuda-build)

Another GPU? [RTX Pro 6000](docs/rtx-pro-6000.md) · [RTX 5090](docs/rtx-5090.md) ·
[one to four local GPUs](docs/local-gpus.md) · [two-GPU rendering](docs/two-gpus.md) ·
[several Sparks](docs/multi-spark.md)

Already installed? [Updates](#updates).

## What you can make

Everything a film needs, each from an open model that runs on your own machine.

| You make | What the studio does | The models and tools behind it |
|---|---|---|
| **Video** | A clip with its own sound from words, a picture or reference pictures. Long takes, and characters that stay the same from shot to shot. | **MiniMax H3** and **FastH3**, with **Ref2VA** for references |
| **Pictures** | Stills, location scouts, storyboard frames, edits of a picture and turnaround sheets of a character. | **Qwen-Image-2.1-Turbo**, **FLUX3-K** Fast and Full (Black Forest Labs), **MOSS-Image** (OpenMOSS), **MiniMax-H3-Image** |
| **Voices** | Spoken lines with direction tags, up to 16 speakers in one text, and a clone of a voice you have the right to use. | **Fish Audio Drama 3** |
| **Songs and music** | A whole song with sung vocals from lyrics and a style, or an instrumental, with a score you can edit. | **MiniMax-Music3**, **YuE2** and **YuE2 FTW 4.6B** |
| **Sound effects and foley** | A sound from words, and foley that watches the clip so each sound lands on what is seen. | **Stable Audio** (Stability AI) and **MMAudio** |
| **Motion graphics** | Titles, captions, slideshows and music videos. | **HyperFrames** (HeyGen) with **GSAP** |
| **A clip, changed** | Remake, Restyle, Fix one thing, Fix far faces, Remove a person, Character Swap, Layer Lab, Layers and Upscale. | **Viggle Remake**, **SAM 3.1** (Meta), **Depth Anything 3** (ByteDance Seed), Akatz Labs' Person Remover and Character Swap, Josh Daws's Layer Lab |
| **Looks** | A LoRA hub with a card for every look: install one, use it, remove it. Train a look of your own. | Community LoRAs, each with its licence on its card; **musubi-tuner** for training |
| **The plan** | Scripts, a film bible, a shot list and storyboards in the Wasserman Slate workflow, and Motion Previs. | Your agent, or the studio's own brain, **NVIDIA Nemotron 3.5 Bolt** |
| **The cut** | A timeline, dailies, a grade and a mix, an HDR finish, and an export to DaVinci Resolve, Premiere Pro or After Effects. | **Tesseract** (Mirage) and FFmpeg |

A model is offered where it is installed and fits the machine's memory. Every model keeps its own licence:
see [Licence, credits and support](#licence-credits-and-support).

## The rooms

The studio is laid out like a production: one room for each job, and a Library that holds everything you make.

| | |
|---|---|
| ![Home: the composer, start cards and the machine](docs/screenshots/home.webp) | ![Story: the film board, Wasserman Slate, First AD](docs/screenshots/story.webp) |
| **Home.** Describe a clip, a picture, a voice line or a song and press Generate. | **Story.** The film board, the Wasserman Slate workflow and the First AD. |
| ![Image: stills, scouts, edits and looks](docs/screenshots/image.webp) | ![Video: clips with sound, long takes, references, Sharp Spec](docs/screenshots/video.webp) |
| **Image.** Stills, scouts, edits and looks. | **Video.** Clips with sound, long takes and references. |
| ![Previs: Motion Previs and your agent](docs/screenshots/previs.webp) | ![Sound: voice lines and songs](docs/screenshots/sound.webp) |
| **Previs.** Motion Previs, with your agent. | **Sound.** Voice lines, songs, effects and foley. |
| ![Edit: timeline, Resolve, dailies, Library](docs/screenshots/edit.webp) | ![Nodes: a canvas over the studio's jobs](docs/screenshots/nodes.webp) |
| **Edit.** The timeline, dailies, DaVinci Resolve and the Library. | **Nodes.** A canvas over the studio's own jobs: words to pictures to clips to a timeline. |
| ![Looks: the LoRA hub as a style library](docs/screenshots/looks.webp) | ![Music: a song with its score in YuE2](docs/screenshots/music-yue2.webp) |
| **Apps & Looks.** One card for every tool and every look. | **Music.** Lyrics and a style to a song, with its score. |
| ![Wasserman's Filmmaker Suite, built in](docs/screenshots/filmmaker-suite.webp) | ![Machine: live readings and storage on a DGX Spark](docs/screenshots/machine.png) |
| **Wasserman's Filmmaker Suite**, built in. | **Machine.** Live memory readings, storage and what is installed. |

- **Your agent** (Claude Code, Codex, Gemini, Grok, Hermes, Copilot or a local model) makes things with the studio's
  own tools. Not sure what to make? It offers ideas for a trailer, a short film, a music video and more, or asks you
  questions first. [How agents use the studio](#agents-renders-and-memory)
- **Learn** has a short lesson for every room and every app, with a search box and a list of goals.
- **More than one machine:** add other Sparks or GPUs as workers and their renders run side by side.
  [Several Sparks](docs/multi-spark.md) · [local GPUs](docs/local-gpus.md)
- **On your phone:** the models stay on your computer and the phone is the screen and the remote.
  [Phone and remote access](docs/user-guide.md#using-it-on-your-phone)

<p>
<img src="docs/screenshots/phone-home.webp" width="30%" alt="Home on a phone: the composer, the queue line and the bottom bar">
<img src="docs/screenshots/phone-more.webp" width="30%" alt="The More sheet on a phone: the Agent, the vaults, Settings, search and updates">
<img src="docs/screenshots/phone-video.webp" width="30%" alt="The Video room on a phone">
</p>

## Change a clip you already made

A clip is not finished when it renders. Recast a person, change one thing, fix a face, take someone out, or leave
notes on the picture and let your agent carry them out. Each pair below is two frames of clips made in the studio on
a DGX Spark, before and after.

<table>
<tr>
<td width="50%"><img src="app/static/art/examples/remake.webp" alt="A woman at a café window, and the same shot with an older man in her place"><br><b>Remake.</b> Say who a person becomes. The camera, the motion and the sound stay.</td>
<td width="50%"><img src="app/static/art/examples/fix.webp" alt="The same café shot before and after her cup becomes a red mug"><br><b>Fix one thing.</b> One sentence changes one detail and keeps the rest of the clip.</td>
</tr>
<tr>
<td><img src="app/static/art/examples/faces.webp" alt="A man far down a station platform, his face before and after the fix"><br><b>Fix far faces.</b> A small, smeared face far from the camera is drawn again and pasted back.</td>
<td><img src="app/static/art/examples/remove.webp" alt="A man with a lantern on a shore, and the shore without him"><br><b>Remove a person.</b> The shot is rebuilt behind them, with what they were holding.</td>
</tr>
<tr>
<td><img src="app/static/art/examples/restyle.webp" alt="A man in a yellow raincoat on a shore, and the same clip as a gouache painting"><br><b>Restyle a clip.</b> The same motion and camera in a new look.</td>
<td><img src="app/static/art/examples/notes.webp" alt="The café shot before and after three notes were carried out"><br><b>Notes for the agent.</b> Mark the picture, type what is wrong, and send every note in one press.</td>
</tr>
<tr>
<td><img src="app/static/art/examples/style-transfer.webp" alt="A cyclist on a seafront, plain and as a linocut print"><br><b>Looks.</b> A LoRA hub with a card for every look: install one, use it, remove it.</td>
<td><img src="app/static/art/examples/transformation.webp" alt="A stone owl on a shore at the start of a clip and transformed at its end"><br><b>Transformation.</b> One of the looks: a thing becomes another across the clip.</td>
</tr>
</table>

## New in 5.0

5.0 is about **changing a clip you already made**, **notes the agent carries out**, and **one room for every app and
look**. The new tools are optional installs on a DGX Spark or an NVIDIA GPU: tick them in the installer's list.

<p>
<img src="app/static/art/app-remake.webp" width="24%" alt="Remake">
<img src="app/static/art/app-layerlab.webp" width="24%" alt="Layer Lab">
<img src="app/static/art/app-faces.webp" width="24%" alt="Fix far faces">
<img src="app/static/art/app-notes.webp" width="24%" alt="Notes">
</p>

- **Remake:** re-shoot a clip with Viggle Remake. Say who a person becomes or what changes; the camera, the motion and
  the sound are kept. Restyle a clip and Fix one thing work through it, so a look holds for the whole clip.
- **Layer Lab** (the way of working and its engine are Josh Daws's Layer Lab): click a thing in a finished shot, then
  move it, resize it, recolour it or hide it, with the real background drawn behind it. **Layers** splits a clip into
  layers for colour, depth fog and defocus.
- **Fix far faces:** a small, smeared face far from the camera is drawn again from the clip's own frames and pasted
  back.
- **Long clips stay whole:** Remake, Restyle, Fix one thing and Fix far faces take a clip of up to 60 s and give it
  back at its own size. A clip longer than one take is worked on in parts that are joined by themselves.
- **Notes beside the player:** mark the picture in the Editor, type what is wrong and send every note to the agent in
  one press. The studio checks the result on the note's own frame.
- **Apps & Looks is one room:** every tool and every look is a card. Rest the pointer on a card to read what it does,
  what you give it and what comes back.
- **Nodes on several machines:** cards that do not wait on each other render side by side, and a Picture or Edit card
  can use MiniMax-H3-Image.
- **Music:** YuE2 FTW 4.6B by goldhub is a second, larger song model.
- **Also:** a Loudness choice on export, Undo and Redo in every tool, one picker for the whole Library, and Learn
  lessons for every room and app.

<p>
<img src="docs/screenshots/nodes-three-clips.webp" alt="Frames of three clips: a bird over the surf, loaves coming out of a brick oven, a sailboat on a misty lake"><br>
These three clips were made at once on three DGX Sparks in 80 s; one Spark took 220 s.
</p>

<p>
<img src="docs/screenshots/nodes-side-by-side.webp" alt="The Nodes canvas: three text cards, each wired to a Clip card with its size, quality, length, look and text encoder">
</p>

Everything in 5.0, and every release before it: [release history](docs/changelog.md).

## Using Studio

- **Story & Production:** import scripts, plan shots, maintain a film bible and build storyboards.
- **Image & Video:** choose a model, make candidates, edit pictures and generate clips with sound.
- **Sound:** Fish Audio Drama 3 voices, MiniMax-Music3/YuE2 songs, effects and Foley where supported.
- **Edit & Finish:** organize takes, grade, mix, create motion graphics and export to an editor.
- **Machine & Settings:** see runtime memory, model installation, qualifications and connected tools.

On Windows, start with the on-page controls and their PowerShell setup commands. Mac/Linux shell recipes live
in the [command-line guide](docs/cli.md); they are not native Windows commands.

Projects, renders and uploads are kept under **`~/ImaginationStudio`**, or `STUDIO_HOME`.
Native Windows environments and models normally live under **`%LOCALAPPDATA%\ImaginationStudio`**.
Back up projects and media before changing installations; model files and Python environments are separate.

### Agents, renders and memory

Every render and processing task runs through Imagination Studio: its page, its job API or its MCP tools
([mcp/README.md](mcp/README.md)), never the render scripts or a separate ComfyUI started beside it. Only the Studio's
queue checks a job's measured memory peak, unloads its own idle modules (voice, songs, ComfyUI's cached models, the
Bolt brain) to make room, waits and then refuses, naming them, when other programs hold the memory, and keeps a floor
under the render. Agents (Claude Code, Codex, Hermes...) read [STUDIO-AGENT.md](STUDIO-AGENT.md): check
`GET /api/memory` before starting a model server of their own, ask `POST /api/memory/release` for room, and never run
a big model beside a render. **Machine → The memory guard** shows the same and has **Release idle modules**.

The one-shot setups also install a per-user machine memory guard (`scripts/memguard.py`: systemd user unit, launchd
agent or a Windows logon task) that has the Studio give memory back before the OOM killer or a hang, and cancels a
render only as the last resort. It never stops your own programs unless you opt in (`--memguard-stop-foreign`,
`-MemoryGuardStopForeign` on Windows). `--no-memguard` (`-NoMemoryGuard`) leaves it out;
`python3 scripts/memguard.py uninstall` removes it. [More](docs/memory-guard.md)

### Updates

Save work and stop through the tray/app launcher before updating. In a clean Git clone, pull the branch you
follow. Mac/Linux installs can then run `bash oneshot-setup.sh --upgrade`; restart afterward.
Native Windows components use their PowerShell setup/verification scripts—do not run the Linux upgrade command
there. The supported Mac/Linux launcher also offers [in-app source updates](docs/installation.md#updating-studio);
source updates and model/runtime installation are separate operations.

### The access key

Studio binds to localhost by default; this computer does not need a browser access key.
Other devices require the Studio access key. Use **Settings → Access key** for the QR code and remote-device
sign-in. Never post keys, tokens or private addresses in issues, logs or screenshots.

[Phone/remote access](docs/user-guide.md#using-it-on-your-phone)

## More about each machine

### More about Windows

**Studio runs natively on Windows; there is no WSL version.** The native GPU setup targets **Windows 11 on Arm with an
NVIDIA RTX Spark**, with 128 GB configurations intended for the full feature set. Smaller machines can use
features that fit their GPU/runtime memory requirements and pass local validation.
Planning, imports, settings and media browsing do not require large model downloads.

The installer clones Studio, sets up the selected components, and registers Desktop/Start shortcuts and a
notification-area tray icon. Review the model licences, download sizes and runtime-fit plan before proceeding.
It is a component/model installation, not just a download-free UI launcher. The tray starts Studio and stops it after
an idle, confirmed stop. [Component selection, UI-only setup and tray details](docs/windows.md).

Already have a local checkout? Register its tray and shortcuts without installing models:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup-windows-desktop.ps1 -Backend native
```

**Add models from Settings → Models & weights:** see download sizes, measured memory usage and setup commands.
Below 128 GiB RAM, setup helps avoid huge downloads unlikely to run; an explicit flag lets you proceed anyway.
See [Windows setup](docs/windows.md) for the details.

**Verify features in Machine → Feature checks.** Checks are opt-in renders on this machine, not background
startup tests. Each passed recipe enables its tested settings; groups run recipes sequentially and retain
individual passes. Failed larger checks do not remove smaller passes.

![Models & weights (left) and Feature checks (right): installed categories, qualifications and observed memory usage](docs/screenshots/windows-setup.webp)

Actual Windows UI: installation, successful checks and failed/unchecked recipes are shown separately.

| Installed physical RAM | Qualification gating and badges |
|---|---|
| Below 128 GiB, or capacity unknown | Required; unverified recipes stay gated |
| **128 GiB or more** | **Off by default and optional**; no qualification run is required just to use an installed feature |

At 128 GiB+, you can turn qualification on if wanted. Diagnostics and individual checks remain available either
way. **Prerequisites, supported settings, backend policy and live memory guards always apply.** The threshold
is a verification-policy default, not a guarantee that every model fits.

GPU memory, Windows commit backing and available system RAM are separate limits; download size is not a RAM
requirement. Adaptive setup currently uses known admission policies, not a complete predictive model for every
recipe. For example, a 64 GB RTX Spark's GPU carve-out may not meet Voice's current requirement even though other
image and sound recipes work. On a 128 GB RTX Spark the firmware gives the GPU about 98 GB and Windows about 30 GB;
the models load straight into the GPU's share ([how](docs/rtx-spark-n1x.md#memory)).

[Native setup, components and qualification](docs/windows.md) ·
[Measured Windows results and troubleshooting](docs/windows-rtx-spark-testing.md) ·
[RTX Spark hardware, memory pools and measurements](docs/rtx-spark-n1x.md)

### More about the Mac

Use Apple silicon and macOS 26+; the fast native video path needs an M5-family chip.
The installer requires **48 GB for pictures only**, **96 GB for the standard video install**, and **128 GB for
Turbo/Ref2VA**. Allow about **185 GB free disk** for the standard setup; optional models need more.
Requirements derive from measurements on an M5 Ultra; smaller Macs and M1–M4 video paths are not equivalent
hardware measurements and may be much slower.

The app in Applications is a local launcher around your clone; rebuild it if you move the clone.

[Mac installation and hardware details](docs/installation.md#install-and-the-one-click-app) ·
[Install flags](docs/installation.md#install-flags)

### More about NVIDIA Linux

**DGX Spark:** GB10, 128 GB unified memory, DGX OS and Docker for the prebuilt engines.
Allow about **125 GB free disk** for the core install, or about **480 GB** with the optional models.
Review the installer checklist; `--all` requests the optional models.
Without Docker, building the CUDA engines requires the supported toolkit and compiler setup.

For other GPUs, use the machine-specific instructions rather than assuming Spark's unified-memory budget:

- [RTX Pro 6000 and local GPU workers](docs/rtx-pro-6000.md)
- [One to four local GPUs: the recipe](docs/local-gpus.md)
- [RTX 5090](docs/rtx-5090.md)
- [Two-GPU rendering](docs/two-gpus.md)
- [Multiple Spark machines](docs/multi-spark.md)

[Linux setup, memory guard and upgrades](docs/installation.md#dgx-spark-cuda-build)

## Documentation

| Guide | Contents |
|---|---|
| [Windows](docs/windows.md) | Native setup, components, qualification and tray |
| [Mac & Linux installation](docs/installation.md) | Hardware, install flags, upgrades, memory guards and workers |
| [Moving an install](docs/moving-an-install.md) | Reusing models and compiled Python packages, similar-machine copies and cross-platform limits |
| [User guide](docs/user-guide.md) | Screenshots, phone access, image/video tools, Slate and the Library |
| [Voice, music and brains](docs/audio-guide.md) | Audio backends, song engines, references and local brains |
| [Production workflows](docs/production-guide.md) | Beat edits, Finish, motion graphics and Motion Previs |
| [LoRAs](docs/lora-guide.md) | Hub, licences, essential adapters and training |
| [Command-line recipes](docs/cli.md) | Mac/Linux image, video and reference commands |
| [Engine notes](docs/engine-notes.md) | Rendering architecture, native engines and audio processing |
| [Performance evidence](docs/performance.md) | Dated measurements and picture-model comparisons |
| [Updating model measurements](docs/model-measurements.md) | Changed-only/forced qualification sweeps and shared JSON |
| [Release history](docs/changelog.md) | What is new in each release |

[Tutorial](TUTORIAL.md) · [Licences and attribution](docs/licensing.md) · [Brand guide](docs/BRAND.md)

## Licence, credits and support

Studio code is **Apache-2.0**: [LICENSE](LICENSE), [NOTICE](NOTICE), [citation](CITATION.cff).
Models and bundled tools retain their own licences. **Qwen-Image-2.1 and MMAudio weights are non-commercial;
MiniMax H3 has territory limits; Fish Audio hosted services need separate licensing.** Check each model's
terms before commercial use. Weights are not redistributed by this repository.

**Keys (drowzeys)** built Studio and its engine integrations with **Sam Wasserman and Wasserman Productions**,
who shaped the filmmaking workflow and Wasserman's Filmmaker Suite. Powered by **TensorFold**; built with
**Qwen**, **Fish Audio** and **MiniMax-Music3**, with contributions from the makers of all the models and tools.
Layer Lab is **Josh Daws**'s [Layer Lab](https://github.com/joshdaws/layer-lab); Remake runs **Viggle AI**'s Viggle
Remake; Fix far faces builds on **Carasibana**'s ComfyUI-H3-FaceRefine; YuE2 FTW is by **goldhub**.
Retain the required attribution in forks and redistributions.

Full credits and notices: [CREDITS.md](CREDITS.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
and [licensing details](docs/licensing.md).
*Named at the request of the TensorFold project: this is an app built on TensorFold, not a TensorFold product.*

Use GitHub **Issues** for bugs/install trouble and **Discussions** for questions and ideas.
Report vulnerabilities privately through GitHub: [SECURITY.md](SECURITY.md).
