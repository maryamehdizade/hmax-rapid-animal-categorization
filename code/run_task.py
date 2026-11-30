"""Fullscreen animal / non-animal task.

The behavioral notebook launches this script with no arguments. A 20 ms
image and its mask stay in this process so Jupyter does not add flip jitter
or take the keyboard.

Blocks follow ``code/behavioral.ipynb``: blocks 1–5 are the training split
and blocks 6–10 are the test split, 120 images each. Within a block, trial
order is a fixed shuffle so the eight class-by-category groups are not shown
as one solid run. Every trial uses the clean image.

    python code/run_task.py
    python code/run_task.py --practice 10

Escape writes the trials collected so far and quits. A trial with no animal
/ non-animal keypress is stored with the choice left blank. It is not scored
incorrect. Decision time is the time from the choice screen's onset until
that key, in milliseconds. ``--practice`` shows that many training-split
images and always writes ``results/behavioral/practice_trials.csv``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_PATH = PROJECT_ROOT / "results" / "model" / "split.csv"
IMAGE_ROOT = PROJECT_ROOT / "data" / "images"
BEHAVIOR_DIR = PROJECT_ROOT / "results" / "behavioral"

ORDER_SEED = 42
MASK_SEED = 43
TRIALS_PER_BLOCK = 120
N_BLOCKS = 10

FIXATION_SEC = 0.500
IMAGE_SEC = 0.020
BLANK_SEC = 0.030
MASK_SEC = 0.080
CONDITION = "clean"

COLUMNS = [
    "subject",
    "block",
    "trial",
    "filename",
    "true_label",
    "category",
    "condition",
    "choice",
    "correct",
    "confidence",
    "decision_time_ms",
]

_SUBJECT_ID = re.compile(r"[A-Za-z0-9_-]{1,32}")
_NAMED_ID_KEYS = {"minus": "-", "hyphen": "-", "underscore": "_"}


def load_split(path: Path = SPLIT_PATH) -> pd.DataFrame:
    """Read the frozen split shared with the model notebook."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} was not found. That file is written once by code/make_split.py."
        )
    split = pd.read_csv(path)
    expected = ["filename", "class", "category", "subset"]
    if list(split.columns) != expected:
        raise ValueError(f"unexpected split columns: {list(split.columns)}")
    return split


def assign_blocks(split: pd.DataFrame) -> pd.DataFrame:
    """Copy the block numbers from ``code/behavioral.ipynb``.

    Within each class-by-category group of a subset, filenames are dealt in
    order across that subset's five blocks. Training images become blocks
    1–5. Test images become blocks 6–10.
    """
    assigned = split.copy()
    assigned["block"] = -1
    for subset, first_block in (("train", 1), ("test", 6)):
        subset_rows = assigned["subset"].eq(subset)
        grouped = assigned.loc[subset_rows].groupby(["class", "category"], sort=True)
        for (_, _), group in grouped:
            ordered = group.sort_values("filename")
            assigned.loc[ordered.index, "block"] = first_block + (
                np.arange(len(ordered)) % 5
            )
    if (assigned["block"] < 1).any():
        raise RuntimeError("a split row was left without a block")
    return assigned


def build_session(split: pd.DataFrame, seed: int = ORDER_SEED) -> pd.DataFrame:
    """Order the 10 blocks and shuffle trials inside each block."""
    assigned = assign_blocks(split)
    rng = np.random.default_rng(seed)
    blocks: list[pd.DataFrame] = []
    for block in range(1, N_BLOCKS + 1):
        rows = assigned.loc[assigned["block"].eq(block)].copy()
        if len(rows) != TRIALS_PER_BLOCK:
            raise RuntimeError(
                f"block {block} has {len(rows)} images; expected {TRIALS_PER_BLOCK}"
            )
        subset = set(rows["subset"])
        expected_subset = "train" if block <= 5 else "test"
        if subset != {expected_subset}:
            raise RuntimeError(f"block {block} is not entirely {expected_subset}")
        rows = rows.iloc[rng.permutation(len(rows))].reset_index(drop=True)
        rows["trial"] = np.arange(1, len(rows) + 1)
        blocks.append(rows)
    session = pd.concat(blocks, ignore_index=True)
    session = session.rename(columns={"class": "true_label"})
    if session["filename"].duplicated().any():
        raise RuntimeError("a filename appears in more than one trial")
    if len(session) != N_BLOCKS * TRIALS_PER_BLOCK:
        raise RuntimeError(f"expected 1200 trials, got {len(session)}")
    return session


def select_trials(session: pd.DataFrame, practice: int | None) -> pd.DataFrame:
    """Return the full session, or the first ``practice`` training trials."""
    if practice is None:
        return session.reset_index(drop=True)
    if practice < 1:
        raise ValueError("--practice must be at least 1")
    training = session.loc[session["subset"].eq("train")]
    if practice > len(training):
        raise ValueError(
            f"--practice {practice} is larger than the {len(training)} training images"
        )
    # Blocks 1–5 are the whole training split and already come first.
    return training.head(practice).reset_index(drop=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fullscreen animal / non-animal task. "
            "No arguments runs 10 blocks of 120. "
            "--practice N runs that many training images and writes "
            "results/behavioral/practice_trials.csv."
        )
    )
    parser.add_argument(
        "--practice",
        type=int,
        metavar="N",
        help=(
            "Show N training-split images and write "
            "results/behavioral/practice_trials.csv."
        ),
    )
    args = parser.parse_args(argv)
    if args.practice is not None and args.practice < 1:
        parser.error("--practice must be at least 1")
    return args


def load_upright_rgb(path: Path) -> np.ndarray:
    """Load one stimulus as uint8 RGB, bottom row first.

    ``ImageStim`` displays a file upright, but a numpy texture is uploaded
    with the first row at the bottom. Flipping here makes the picture and
    its scrambled mask share that orientation.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise RuntimeError(f"{path} is not an RGB image (shape {rgb.shape})")
    return np.ascontiguousarray(np.flipud(rgb))


def to_texture(image: np.ndarray) -> np.ndarray:
    """Map uint8 RGB to the float texture range ImageStim expects, -1 to 1."""
    texture = image.astype(np.float32)
    texture *= np.float32(1.0 / 127.5)
    texture -= np.float32(1.0)
    return np.ascontiguousarray(texture)


def scramble_pixels(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute pixel locations. Channels of a pixel stay together."""
    if image.ndim == 2:
        flat = image.reshape(-1)
        scrambled = flat[rng.permutation(flat.shape[0])]
        return np.ascontiguousarray(scrambled.reshape(image.shape))
    if image.ndim != 3:
        raise ValueError(f"expected an image array, got shape {image.shape}")
    flat = image.reshape(-1, image.shape[-1])
    scrambled = flat[rng.permutation(flat.shape[0])]
    return np.ascontiguousarray(scrambled.reshape(image.shape))


def score_choice(choice: str | None, true_label: str) -> int | None:
    """1 or 0 when a choice was made. A missing choice stays missing."""
    if choice is None:
        return None
    return int(choice == true_label)


def choice_from_key(name: str) -> str | None:
    """Left is Animal and Right is Non-Animal. Any other key is not a choice."""
    if name == "left":
        return "Animal"
    if name == "right":
        return "Non-Animal"
    return None


def decision_time_ms(seconds: float | None) -> int | None:
    """Convert a choice-screen reaction time to whole milliseconds."""
    if seconds is None:
        return None
    return max(0, int(round(float(seconds) * 1000.0)))


def make_row(
    subject: str,
    record: dict,
    choice: str | None,
    confidence: int | None,
    decision_time_ms: int | None,
) -> dict:
    return {
        "subject": subject,
        "block": int(record["block"]),
        "trial": int(record["trial"]),
        "filename": record["filename"],
        "true_label": record["true_label"],
        "category": record["category"],
        "condition": CONDITION,
        "choice": choice,
        "correct": score_choice(choice, record["true_label"]),
        "confidence": confidence,
        "decision_time_ms": decision_time_ms,
    }


def write_trials(path: Path, rows: list[dict]) -> None:
    """Write the trial log. Missing choice, correct, confidence, and time stay blank."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=COLUMNS)
    for column in ("correct", "confidence", "decision_time_ms"):
        frame[column] = pd.array(frame[column], dtype="Int64")
    frame.to_csv(path, index=False, na_rep="")


def trial_file(subject: str, practice: bool) -> Path:
    name = "practice_trials.csv" if practice else f"{subject}_trials.csv"
    return BEHAVIOR_DIR / name


def trial_path_taken(path: Path) -> bool:
    """True when a trial file with this name already exists.

    macOS volumes are usually case-insensitive, so ``S1_trials.csv`` and
    ``s1_trials.csv`` are the same file and must not be overwritten.
    """
    if not path.parent.is_dir():
        return False
    target = path.name.casefold()
    return any(
        child.is_file() and child.name.casefold() == target
        for child in path.parent.iterdir()
    )


def sanitize_subject(text: str) -> str | None:
    cleaned = text.strip()
    if _SUBJECT_ID.fullmatch(cleaned) is None:
        return None
    return cleaned


def _import_psychopy():
    """Import PsychoPy and keep Escape available for a save-and-quit."""
    try:
        from psychopy import prefs

        # Clear this before event installs its shutdown callback.
        try:
            prefs.general["shutdownKey"] = ""
        except Exception:
            pass
        from psychopy import core, event, logging, visual
    except ImportError as exc:
        raise SystemExit(
            "PsychoPy is not installed. From the project environment run: "
            "python -m pip install psychopy==2026.2.5"
        ) from exc
    logging.console.setLevel(logging.ERROR)
    _release_escape(event)
    return core, event, visual


def _release_escape(event) -> None:
    """Drop global quit keys so Escape can save the trial file first."""
    try:
        event.globalKeys.remove("all")
    except Exception:
        return


def _pressed_escape(event) -> bool:
    """Drop every queued key. Return whether Escape was one of them."""
    return "escape" in event.getKeys()


def _hold(win, event, clock, draw, seconds: float, frame_period: float) -> bool:
    """Leave one stimulus on screen for ``seconds``. False means Escape."""
    if draw is not None:
        draw()
    win.flip()
    clock.reset()
    limit = seconds - 0.5 * frame_period
    while clock.getTime() < limit:
        if _pressed_escape(event):
            return False
        if draw is not None:
            draw()
        win.flip()
    return not _pressed_escape(event)


def _wait_for(win, event, text, message: str, accepted: set[str]) -> str | None:
    """Show ``message`` until Space (or another accepted key) or Escape."""
    event.clearEvents()
    text.text = message
    while True:
        text.draw()
        win.flip()
        for name in event.getKeys():
            if name == "escape":
                return None
            if name in accepted:
                return name


def _id_character(name: str) -> str | None:
    if name in _NAMED_ID_KEYS:
        return _NAMED_ID_KEYS[name]
    if len(name) == 1 and (name.isalnum() or name in "-_"):
        return name
    return None


def _digit(name: str) -> str | None:
    if len(name) == 1 and name.isdigit():
        return name
    if name.startswith("num_") and len(name) == 5 and name[4].isdigit():
        return name[4]
    return None


def _ask_subject(win, event, text, practice: bool) -> str | None:
    typed = ""
    notice = "Letters and digits, for example s1."
    event.clearEvents()
    while True:
        text.text = f"Anonymous subject id\n\n{notice}\n\n{typed}"
        text.draw()
        win.flip()
        for name in event.getKeys():
            if name == "escape":
                return None
            if name in {"return", "num_enter"}:
                subject = sanitize_subject(typed)
                if subject is None:
                    notice = "Use 1 to 32 letters, digits, underscores, or hyphens."
                    continue
                path = trial_file(subject, practice)
                if not practice and path.name.casefold() == "practice_trials.csv":
                    notice = "That id is reserved for the practice file. Choose another."
                    continue
                if not practice and trial_path_taken(path):
                    notice = (
                        f"{path.name} already exists. "
                        "Choose a different id so that file is kept."
                    )
                    continue
                return subject
            if name in {"backspace", "delete"}:
                typed = typed[:-1]
                continue
            character = _id_character(name)
            if character is not None and len(typed) < 32:
                typed += character


def _collect_choice(win, event, clock, text) -> tuple[str | None, int | None]:
    """Wait for Left (Animal) or Right (Non-Animal). Escape leaves the choice blank."""
    text.text = "Left arrow: Animal\n\nRight arrow: Non-Animal"
    text.draw()
    # Both run on the flip that reveals the prompt, so the clock starts then
    # and keys pressed during the mask are not the choice.
    win.callOnFlip(event.clearEvents)
    win.callOnFlip(clock.reset)
    win.flip()
    while True:
        # Poll time is within one frame of the keypress. getKeys returns the
        # key-down event even if the key was released before this check.
        keys = event.getKeys(keyList=["left", "right", "escape"])
        if keys:
            name = keys[0]
            if not isinstance(name, str):
                name = name[0]
            if name == "escape" or choice_from_key(name) is None:
                return None, None
            return choice_from_key(name), decision_time_ms(clock.getTime())
        text.draw()
        win.flip()


def _collect_confidence(win, event, text) -> int | None:
    """Read a typed 0–100. Escape leaves confidence blank and stops the session."""
    typed = ""
    notice = "Type a whole number from 0 to 100, then press Enter."
    event.clearEvents()
    while True:
        text.text = f"Confidence\n\n{notice}\n\n{typed}"
        text.draw()
        win.flip()
        keys = event.getKeys()
        if not keys:
            continue
        for name in keys:
            if name == "escape":
                return None
            if name in {"return", "num_enter"}:
                if typed.isdigit() and 0 <= int(typed) <= 100:
                    return int(typed)
                notice = "Enter a whole number from 0 to 100, then press Enter."
                continue
            if name in {"backspace", "delete"}:
                typed = typed[:-1]
                continue
            digit = _digit(name)
            if digit is not None and len(typed) < 3:
                typed += digit


def _instruction_text(n_trials: int, practice: bool) -> str:
    response = (
        "A cross, then a brief image, a gray screen, and a scrambled mask.\n"
        "Left arrow = Animal. Right arrow = Non-Animal.\n"
        "Then type your confidence from 0 to 100 and press Enter."
    )
    if practice:
        return (
            f"Practice: {n_trials} training images.\n"
            "This does not start the full session.\n\n"
            f"{response}\n\n"
            "Press Space to start. Escape saves and quits."
        )
    return (
        f"{n_trials} images in 10 blocks of 120.\n"
        "Blocks 1–5 are training images. Blocks 6–10 are test images.\n\n"
        f"{response}\n\n"
        "Press Space between blocks. Escape saves and quits."
    )


def _show_texture(stim, texture: np.ndarray) -> None:
    """Upload one frame before the timed sequence draws it."""
    stim.image = texture
    stim.size = (texture.shape[1], texture.shape[0])


def run_display(
    trials: pd.DataFrame,
    images: list[np.ndarray],
    practice: bool,
) -> Path | None:
    """Run the fullscreen loop. Return the CSV path when at least one row was saved."""
    if len(trials) != len(images):
        raise RuntimeError("each trial needs one image")
    if not images:
        raise RuntimeError("the session has no images")
    core, event, visual = _import_psychopy()
    win = None
    rows: list[dict] = []
    destination: Path | None = None
    try:
        win = visual.Window(
            fullscr=True,
            units="pix",
            # In PsychoPy's rgb space, 0 is mid-gray and -1 is black.
            color=0.0,
            colorSpace="rgb",
            waitBlanking=True,
            allowGUI=True,
            autoLog=False,
        )
        win.mouseVisible = False
        try:
            win.winHandle.activate()
        except Exception:
            pass
        _release_escape(event)
        clock = core.Clock()
        rate = win.getActualFrameRate(
            nIdentical=10, nMaxFrames=120, nWarmUpFrames=10
        )
        frame_period = (1.0 / float(rate)) if rate else (1.0 / 60.0)
        if rate:
            print(f"frame rate: {float(rate):.2f} Hz")
        else:
            print("frame rate was not measured; timing assumes 60 Hz")

        text = visual.TextStim(
            win,
            text="",
            height=36,
            color=1.0,
            colorSpace="rgb",
            wrapWidth=max(800, int(win.size[0] * 0.75)),
            autoLog=False,
        )
        fixation = visual.TextStim(
            win,
            text="+",
            height=64,
            color=1.0,
            colorSpace="rgb",
            autoLog=False,
        )
        height, width = images[0].shape[:2]
        placeholder = np.zeros((height, width, 3), dtype=np.float32)
        image_stim = visual.ImageStim(
            win,
            image=placeholder,
            size=(width, height),
            units="pix",
            interpolate=False,
            autoLog=False,
        )
        mask_stim = visual.ImageStim(
            win,
            image=placeholder,
            size=(width, height),
            units="pix",
            interpolate=False,
            autoLog=False,
        )
        subject = _ask_subject(win, event, text, practice)
        if subject is not None:
            destination = trial_file(subject, practice)
            started = _wait_for(
                win,
                event,
                text,
                _instruction_text(len(trials), practice),
                {"space"},
            )
        else:
            started = None
        if subject is not None and started is not None:
            records = trials.to_dict(orient="records")
            mask_rng = np.random.default_rng(MASK_SEED)
            previous_block: int | None = None
            for record, image in zip(records, images, strict=True):
                block = int(record["block"])
                if previous_block is not None and block != previous_block:
                    rest = (
                        f"Block {previous_block} is finished.\n\n"
                        "Rest.\n\n"
                        "Press Space to continue."
                    )
                    if _wait_for(win, event, text, rest, {"space"}) is None:
                        break
                previous_block = block
                # Upload both frames before fixation so the 20/30/80 ms
                # sequence is only flips, not a disk or texture stall.
                _show_texture(image_stim, to_texture(image))
                _show_texture(mask_stim, to_texture(scramble_pixels(image, mask_rng)))
                event.clearEvents()

                if not _hold(
                    win, event, clock, fixation.draw, FIXATION_SEC, frame_period
                ):
                    break
                if not _hold(
                    win, event, clock, image_stim.draw, IMAGE_SEC, frame_period
                ):
                    break
                if not _hold(win, event, clock, None, BLANK_SEC, frame_period):
                    break
                if not _hold(
                    win, event, clock, mask_stim.draw, MASK_SEC, frame_period
                ):
                    break

                choice, response_ms = _collect_choice(win, event, clock, text)
                if choice is None:
                    rows.append(make_row(subject, record, None, None, None))
                    write_trials(destination, rows)
                    break
                confidence = _collect_confidence(win, event, text)
                rows.append(make_row(subject, record, choice, confidence, response_ms))
                write_trials(destination, rows)
                if confidence is None:
                    break

            if rows and destination is not None:
                _wait_for(
                    win,
                    event,
                    text,
                    (
                        f"Saved {len(rows)} trials.\n\n"
                        f"{destination.name}\n\n"
                        "Press Space to close."
                    ),
                    {"space"},
                )
    finally:
        if destination is not None and rows:
            write_trials(destination, rows)
        if win is not None:
            win.close()
    if not rows:
        print("no trials saved")
        return None
    print(f"saved {len(rows)} trials to {destination}")
    return destination


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _import_psychopy()
    trials = select_trials(build_session(load_split()), args.practice)
    label = "practice" if args.practice is not None else "session"
    print(f"loading {len(trials)} images for the {label}")
    images = [
        load_upright_rgb(IMAGE_ROOT / filename) for filename in trials["filename"]
    ]
    run_display(trials, images, practice=args.practice is not None)


if __name__ == "__main__":
    main()
