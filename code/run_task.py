"""Fullscreen animal / non-animal task.

The behavioral notebook launches this script with no arguments. A 20 ms
image and its mask stay in this process so Jupyter does not add flip jitter
or take the keyboard.

Blocks follow ``code/behavioral.ipynb``: blocks 1–5 are the training split
and blocks 6–10 are the test split, 120 images each. Within a block, trial
order is a fixed shuffle so the eight class-by-category groups are not shown
as one solid run. Blocks 1–8 show the original image. Block 9 adds Gaussian
noise. Block 10 rotates the image by a random angle. The mask is a pixel
scramble of the image that was shown.

    python code/run_task.py
    python code/run_task.py --practice 10

Escape during a trial writes the trials collected so far and quits. A trial
with no animal / non-animal keypress is stored with the choice left blank.
It is not scored incorrect. Decision time is the time from the choice
screen's onset until that key, in milliseconds. After each completed block
the subject sees accuracy by category, mean confidence, and mean decision
time. Space starts the next block and Escape stops. The same id resumes at
the next unfinished trial; a file that does not match this session, or a
finished session, is left unchanged. The last block gets the same report
before the save screen. ``--practice`` shows that many training-split
images and always writes ``results/behavioral/practice_trials.csv``.
Practice does not resume.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from dataclasses import dataclass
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
CONDITION_SEED = 44
TRIALS_PER_BLOCK = 120
N_BLOCKS = 10
CATEGORIES = ("Head", "Near-Body", "Middle-Body", "Far-Body")

FIXATION_SEC = 0.500
IMAGE_SEC = 0.020
BLANK_SEC = 0.030
MASK_SEC = 0.080

CONDITION_ORIGINAL = "original"
CONDITION_NOISE = "noise"
CONDITION_ROTATION = "rotation"
NOISE_SIGMA = 30.0
ROTATION_FILL = (128, 128, 128)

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
        rows["condition"] = condition_for_block(block)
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
    practice_rows = training.head(practice).reset_index(drop=True)
    if not practice_rows["condition"].eq(CONDITION_ORIGINAL).all():
        raise RuntimeError("practice trials must stay original")
    return practice_rows


def condition_for_block(block: int) -> str:
    """Blocks 1–8 are original. Block 9 is noise. Block 10 is rotation."""
    if block == 9:
        return CONDITION_NOISE
    if block == 10:
        return CONDITION_ROTATION
    return CONDITION_ORIGINAL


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


def _stable_rng(filename: str, condition: str) -> np.random.Generator:
    """Same filename and condition always draw the same noise or angle."""
    material = f"{CONDITION_SEED}:{condition}:{filename}".encode()
    seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
    return np.random.default_rng(seed)


def add_gaussian_noise(
    image: np.ndarray,
    rng: np.random.Generator,
    sigma: float = NOISE_SIGMA,
) -> np.ndarray:
    """Add i.i.d. Gaussian noise and clip to uint8."""
    noise = rng.normal(0.0, sigma, size=image.shape)
    noisy = np.clip(image.astype(np.float64) + noise, 0.0, 255.0)
    return np.ascontiguousarray(noisy.astype(np.uint8))


def rotate_image(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotate by a random integer angle in 0–359. Corners fill with mid-gray."""
    angle = int(rng.integers(0, 360))
    rotated = Image.fromarray(image).rotate(
        angle,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=ROTATION_FILL,
    )
    return np.ascontiguousarray(np.asarray(rotated))


def apply_condition(
    image: np.ndarray,
    condition: str,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return the original image, or the noisy or rotated copy shown on that trial."""
    if condition == CONDITION_ORIGINAL:
        return np.ascontiguousarray(image)
    if rng is None:
        raise ValueError(f"{condition} needs an RNG")
    if condition == CONDITION_NOISE:
        return add_gaussian_noise(image, rng)
    if condition == CONDITION_ROTATION:
        return rotate_image(image, rng)
    raise ValueError(f"unknown condition: {condition}")


def _pixel_count(image: np.ndarray) -> int:
    """Pixels in one image. Channels stay with their pixel."""
    if image.ndim == 2:
        return int(image.shape[0] * image.shape[1])
    if image.ndim == 3:
        return int(image.shape[0] * image.shape[1])
    raise ValueError(f"expected an image array, got shape {image.shape}")


def scramble_pixels(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute pixel locations. Channels of a pixel stay together."""
    n_pixels = _pixel_count(image)
    if image.ndim == 2:
        flat = image.reshape(-1)
        scrambled = flat[rng.permutation(n_pixels)]
        return np.ascontiguousarray(scrambled.reshape(image.shape))
    flat = image.reshape(-1, image.shape[-1])
    scrambled = flat[rng.permutation(n_pixels)]
    return np.ascontiguousarray(scrambled.reshape(image.shape))


def catch_up_mask_rng(rng: np.random.Generator, images: list[np.ndarray]) -> None:
    """Advance the mask stream once per trial that will not be shown again.

    The mask seed is one stream for the whole session. Each scramble draws
    ``permutation`` of that image's pixel count. Burning those draws for the
    finished trials keeps later masks aligned with an uninterrupted run.
    """
    for image in images:
        rng.permutation(_pixel_count(image))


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
        "condition": record["condition"],
        "choice": choice,
        "correct": score_choice(choice, record["true_label"]),
        "confidence": confidence,
        "decision_time_ms": decision_time_ms,
    }


def _accuracy_text(rows: list[dict]) -> str:
    """Percent and counts from trials with a choice. Empty groups are an em dash."""
    scored = [row for row in rows if row["correct"] is not None]
    if not scored:
        return "—"
    n_correct = sum(int(row["correct"]) for row in scored)
    n = len(scored)
    percent = int(round(100.0 * n_correct / n))
    return f"{percent}% ({n_correct}/{n})"


def _confidence_text(rows: list[dict]) -> str:
    """Mean confidence from trials with a rating. Empty groups are an em dash."""
    rated = [int(row["confidence"]) for row in rows if row["confidence"] is not None]
    if not rated:
        return "—"
    return str(int(round(sum(rated) / len(rated))))


def _mean_rt_text(rows: list[dict]) -> str | None:
    times = [
        int(row["decision_time_ms"])
        for row in rows
        if row["decision_time_ms"] is not None
    ]
    if not times:
        return None
    return f"{int(round(sum(times) / len(times)))} ms"


def _stats_line(label: str, rows: list[dict], extra: str = "") -> str:
    acc = _accuracy_text(rows)
    conf = _confidence_text(rows)
    if acc == "—" and conf == "—":
        line = f"{label:<14} —"
    else:
        line = f"{label:<14} {acc:<14}  conf {conf}"
    if extra:
        line = f"{line}   {extra}"
    return line


def _block_report(rows: list[dict], block: int, n_blocks: int) -> str:
    """Format accuracy, confidence, and timing for one completed block."""
    block_rows = [row for row in rows if int(row["block"]) == int(block)]
    lines = [f"Block {block} of {n_blocks}", ""]
    for category in CATEGORIES:
        group = [row for row in block_rows if row["category"] == category]
        lines.append(_stats_line(category, group))
    rt = _mean_rt_text(block_rows)
    lines.append("")
    lines.append(_stats_line("Overall", block_rows, extra=rt or ""))
    missed = sum(1 for row in block_rows if row["choice"] is None)
    lines.append(f"Missed {missed}")
    lines.append(f"{'Session so far':<14} {_accuracy_text(rows)}")
    return "\n".join(lines)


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


def locate_trial_file(path: Path) -> Path | None:
    """Return the existing trial file whose name matches ``path``, ignoring case.

    macOS volumes are usually case-insensitive, so ``S1_trials.csv`` and
    ``s1_trials.csv`` are the same file.
    """
    if not path.parent.is_dir():
        return None
    target = path.name.casefold()
    for child in path.parent.iterdir():
        if child.is_file() and child.name.casefold() == target:
            return child
    return None


def trial_path_taken(path: Path) -> bool:
    """True when a trial file with this name already exists."""
    return locate_trial_file(path) is not None


def _missing(value: object) -> bool:
    """True for a blank CSV cell."""
    if isinstance(value, (list, tuple, dict, np.ndarray)):
        return False
    if isinstance(value, str):
        return value.strip() == ""
    return bool(pd.isna(value))


def _whole_int(value: object) -> int | None:
    """Return a whole number stored in a CSV cell, or None when it is blank."""
    if _missing(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or not number.is_integer():
        return None
    return int(number)


def _cell_text(value: object) -> str | None:
    if _missing(value):
        return None
    return str(value)


def _trial_finished(row: pd.Series) -> bool:
    """A trial is finished when it has both a choice and a confidence."""
    return _cell_text(row["choice"]) is not None and _whole_int(row["confidence"]) is not None


def _identity_matches(saved: pd.Series, planned: pd.Series) -> bool:
    """True when one saved row is the planned trial at that position.

    Saved condition ``clean`` is the earlier name for ``original``.
    """
    for column in ("block", "trial"):
        if _whole_int(saved[column]) != int(planned[column]):
            return False
    for column in ("filename", "true_label", "category"):
        if _cell_text(saved[column]) != str(planned[column]):
            return False
    saved_condition = _cell_text(saved["condition"])
    if saved_condition == "clean":
        saved_condition = CONDITION_ORIGINAL
    return saved_condition == str(planned["condition"])


def _saved_trial(row: pd.Series) -> dict:
    """Copy one finished CSV row into the dict shape ``write_trials`` expects."""
    return {
        "subject": str(row["subject"]),
        "block": int(row["block"]),
        "trial": int(row["trial"]),
        "filename": str(row["filename"]),
        "true_label": str(row["true_label"]),
        "category": str(row["category"]),
        "condition": str(row["condition"]),
        "choice": str(row["choice"]),
        "correct": _whole_int(row["correct"]),
        "confidence": _whole_int(row["confidence"]),
        "decision_time_ms": _whole_int(row["decision_time_ms"]),
    }


@dataclass(frozen=True)
class SavedPrefix:
    """Finished trials that match the start of the planned session."""

    path: Path
    subject: str | None
    rows: list[dict]


def _resume_notice(path: Path, finished: bool) -> str:
    if finished:
        reason = "is already a finished session"
    else:
        reason = "does not match this session"
    return (
        f"{path.name} {reason}. "
        "Choose a different id so that file is kept."
    )


def read_resume_prefix(path: Path, session: pd.DataFrame) -> SavedPrefix | str:
    """Return a partial prefix of ``session``, or a notice that refuses the id.

    The kept rows are the leading finished trials. A finished trial has a
    choice and a confidence. One trailing aborted row is dropped so that
    trial can be shown again. Anything else, and a session that is already
    complete, refuses the id. This function does not write the file.
    """
    try:
        saved = pd.read_csv(path)
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError):
        return _resume_notice(path, finished=False)
    if any(column not in saved.columns for column in COLUMNS):
        return _resume_notice(path, finished=False)

    finished_count = 0
    while finished_count < len(saved) and _trial_finished(saved.iloc[finished_count]):
        finished_count += 1
    trailing = len(saved) - finished_count
    if trailing > 1 or finished_count > len(session):
        return _resume_notice(path, finished=False)
    for index in range(finished_count):
        if not _identity_matches(saved.iloc[index], session.iloc[index]):
            return _resume_notice(path, finished=False)
    if trailing == 1:
        abort_at = finished_count
        if abort_at >= len(session) or not _identity_matches(
            saved.iloc[abort_at], session.iloc[abort_at]
        ):
            return _resume_notice(path, finished=False)
    if finished_count == len(session):
        return _resume_notice(path, finished=True)

    subjects: list[str] = []
    for index in range(len(saved)):
        subject = _cell_text(saved.iloc[index]["subject"])
        if subject is None:
            if index < finished_count:
                return _resume_notice(path, finished=False)
            continue
        subjects.append(subject)
    if any(subject != subjects[0] for subject in subjects):
        return _resume_notice(path, finished=False)
    rows = [_saved_trial(saved.iloc[index]) for index in range(finished_count)]
    on_disk = subjects[0] if subjects else None
    return SavedPrefix(path=path, subject=on_disk, rows=rows)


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


def _ask_subject(
    win,
    event,
    text,
    practice: bool,
    trials: pd.DataFrame,
) -> tuple[str, Path, list[dict], bool] | None:
    """Return subject, csv path, finished rows, and whether a file is continued.

    None means Escape. A new id has an empty row list. Practice always starts
    over and writes ``practice_trials.csv``.
    """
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
                if practice:
                    return subject, path, [], False
                existing = locate_trial_file(path)
                if existing is None:
                    return subject, path, [], False
                found = read_resume_prefix(existing, trials)
                if isinstance(found, str):
                    notice = found
                    continue
                subject_name = found.subject if found.subject is not None else subject
                return subject_name, found.path, found.rows, True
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


def _instruction_text(
    n_trials: int,
    practice: bool,
    next_trial: tuple[int, int] | None = None,
) -> str:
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
    where = ""
    if next_trial is not None:
        block, trial = next_trial
        where = f"Next: block {block}, trial {trial}.\n\n"
    return (
        f"{where}"
        f"{n_trials} images in 10 blocks of 120.\n"
        "Blocks 1–5 are training images. Blocks 6–8 are original test images.\n"
        "Block 9 adds Gaussian noise (sigma 30). "
        "Block 10 rotates each image by a random angle.\n\n"
        f"{response}\n\n"
        "Press Space to start. After each block, Space starts the next one and Escape stops.\n"
        "The same id resumes the next unfinished trial."
    )


def _between_blocks_text(report: str, extra: str, practice: bool) -> str:
    """Rest screen after a block. Space starts the next block."""
    if practice:
        follow = "Press Space to continue."
    else:
        follow = (
            "Press Space to start the next block. Escape stops.\n"
            "The same id resumes from this file."
        )
    return f"{report}\n\nRest.{extra}\n\n{follow}"


def _saved_text(
    n_rows: int,
    name: str,
    *,
    practice: bool,
    complete: bool,
) -> str:
    """Closing screen. The same id resumes only while trials remain."""
    lines = [f"Saved {n_rows} trials.", "", name, ""]
    if not practice and not complete:
        lines.append("The same id resumes the next unfinished trial.")
        lines.append("")
    lines.append("Press Space to close.")
    return "\n".join(lines)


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
        answer = _ask_subject(win, event, text, practice, trials)
        if answer is None:
            started = None
        else:
            subject, path, kept, resumed = answer
            next_trial = None
            if resumed:
                upcoming = trials.iloc[len(kept)]
                next_trial = (int(upcoming["block"]), int(upcoming["trial"]))
            started = _wait_for(
                win,
                event,
                text,
                _instruction_text(len(trials), practice, next_trial),
                {"space"},
            )
            if started is not None:
                destination = path
                rows = list(kept)
        if started is not None:
            records = trials.to_dict(orient="records")
            n_session_blocks = int(trials["block"].nunique())
            start = len(rows)
            mask_rng = np.random.default_rng(MASK_SEED)
            catch_up_mask_rng(mask_rng, images[:start])
            previous_block: int | None = None
            last_reported_block: int | None = None
            for record, image in zip(records[start:], images[start:], strict=True):
                block = int(record["block"])
                if previous_block is not None and block != previous_block:
                    extra = ""
                    if block == 9:
                        extra = "\n\nThe next block adds Gaussian noise to each image."
                    elif block == 10:
                        extra = "\n\nThe next block rotates each image by a random angle."
                    report = _block_report(rows, previous_block, n_session_blocks)
                    print(report)
                    rest = _between_blocks_text(report, extra, practice)
                    last_reported_block = previous_block
                    if _wait_for(win, event, text, rest, {"space"}) is None:
                        break
                previous_block = block
                # Upload both frames before fixation so the 20/30/80 ms
                # sequence is only flips, not a disk or texture stall.
                shown = apply_condition(
                    image,
                    record["condition"],
                    _stable_rng(record["filename"], record["condition"]),
                )
                _show_texture(image_stim, to_texture(shown))
                _show_texture(mask_stim, to_texture(scramble_pixels(shown, mask_rng)))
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
                last_block = int(rows[-1]["block"])
                n_expected = sum(
                    1 for rec in records if int(rec["block"]) == last_block
                )
                n_collected = sum(
                    1 for row in rows if int(row["block"]) == last_block
                )
                if (
                    n_collected == n_expected
                    and last_block != last_reported_block
                ):
                    report = _block_report(rows, last_block, n_session_blocks)
                    print(report)
                    _wait_for(
                        win,
                        event,
                        text,
                        (
                            f"{report}\n\n"
                            "Rest.\n\n"
                            "Press Space to continue."
                        ),
                        {"space"},
                    )
                complete = len(rows) == len(records) and all(
                    row["choice"] is not None and row["confidence"] is not None
                    for row in rows
                )
                _wait_for(
                    win,
                    event,
                    text,
                    _saved_text(
                        len(rows),
                        destination.name,
                        practice=practice,
                        complete=complete,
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
