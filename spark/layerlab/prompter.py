"""Write a Viggle Remake edit prompt (six-section format) with Claude Code (headless), looking at the frames; without\nClaude Code signed in on this machine, or if it does not answer, the studio writes a plain one (app/remake.py: prompt_for).\nFrom joshdaws/layer-lab (MIT, LICENSE beside this file)."""
import subprocess, json, os, sys
import config
sys.path.append(os.path.join(config.STUDIO_DIR, "app"))   # last, so nothing there shadows ComfyUI's own modules


def plain_prompt(change, frames, pictures, pins):
    import remake
    return remake.prompt_for("edit", frames, pictures, pins, change)


def write(task, plain, source_frames, ref_frames, pins, seconds, frames, fps=24, out=None, log=print):
    """task: plain-English edit. source_frames: [(png, time_s)] stills of the ORIGINAL clip.
    ref_frames: [png] edited target keyframes, pinned at frame indices `pins`. plain: what the studio's own prompt says changes."""
    studio = plain_prompt(plain, frames, len(ref_frames), pins)
    if not config.claude_signed_in():
        log("writing the prompt in the studio"); txt = studio
        if out: open(out, "w").write(txt)
        return txt
    stamps = ", ".join(f"<Picture {i+1}> at 00:{p/fps:06.3f}" for i, p in enumerate(pins))
    files = "\n".join(f"- original clip at {t:.2f}s: {p}" for p, t in source_frames) + "\n" + "\n".join(f"- <Picture {i+1}> (edited target frame, pinned at frame {pins[i]}): {p}" for i, p in enumerate(ref_frames))
    ask = f"""You write prompts for Viggle Remake, a video-to-video edit model on MiniMax H3. Look at these image files with your Read tool:
{files}

The clip is {seconds:.3f} s at {fps} fps. The edit: {task}
The edited target frames are pixel-exact frames of the wanted result ({stamps}).

Write ONE prompt in exactly the format of the example below (sections subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music). Rules:
- Describe the real scene you see (setting, people, objects, light, camera move) concretely and literally.
- Define the edited object as a <Subject> with a precise description and say exactly where it is in the source and where it must be in the target (left/right third, on what surface, in front of or behind what).
- In retention_analysis say every other element is fully_preserved and copied frame for frame, including any person's motion; the edited subject is moved/removed as asked.
- In detailed_description, walk through the shot with timestamps and say at which timestamps the scene matches each <Picture N>.
- overall_soundscape: The soundtrack of <Video 1>, unchanged. non_diegetic_music: N/A
Output only the prompt text, nothing else.

EXAMPLE:
{studio}"""
    try:
        r = subprocess.run([config.CLAUDE_BIN, "-p", ask, "--allowedTools", "Read", "--model", config.CLAUDE_MODEL], capture_output=True, text=True, timeout=600)
        txt = r.stdout.strip()
        if r.returncode != 0 or "subject_definitions" not in txt:
            raise RuntimeError(f"exit {r.returncode}: " + (r.stderr or txt)[-300:])
        txt = txt[txt.find("subject_definitions"):]
        log("prompt written by Claude Code")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        log("Claude Code did not write the prompt, the studio did: " + str(error)[:200]); txt = studio
    if out: open(out, "w").write(txt)
    return txt
