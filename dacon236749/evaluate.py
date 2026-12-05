"""Validate predictions and score a labeled local validation set.

Official formula, checked 2026-09-19:
https://dacon.io/competitions/official/236749/overview/evaluation
Never use hidden evaluation data to fit or tune a model.
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


TARGETS = ["FILE_FAKE", "VOICE_FAKE", "MUSIC_FAKE", "VOICE_PRESENT", "MUSIC_PRESENT"]
COLUMNS = ["ID"] + [name + "_PROB" for name in TARGETS]


def validate_ids(frame):
    if "ID" not in frame or frame.empty:
        raise ValueError("CSV must have ID and at least one row")
    ids = frame["ID"]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("IDs must be nonempty and unique")


def validate_predictions(frame, expected_ids=None):
    if list(frame.columns) != COLUMNS:
        raise ValueError("Expected columns in order: " + ", ".join(COLUMNS))
    validate_ids(frame)
    values = frame[COLUMNS[1:]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("All predictions must be finite probabilities in [0, 1]")
    if expected_ids is not None:
        expected = pd.DataFrame({"ID": list(expected_ids)})
        validate_ids(expected)
        if set(frame.ID) != set(expected.ID):
            raise ValueError("Prediction IDs do not match expected IDs")


def require_binary(values, name, both=False):
    values = np.asarray(values, dtype=float)
    if not np.isin(values, [0, 1]).all():
        raise ValueError(name + " must contain binary labels")
    if both and np.unique(values).size != 2:
        raise ValueError(name + " needs both classes for scoring")


def eer(labels, scores):
    require_binary(labels, "EER labels", both=True)
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1, drop_intermediate=False)
    fnr = 1 - tpr
    index = np.argmin(np.abs(fpr - fnr))
    return float((fpr[index] + fnr[index]) / 2)


def evaluate(labels, predictions):
    validate_ids(labels)
    if any(name not in labels for name in TARGETS):
        raise ValueError("Labels require columns: ID, " + ", ".join(TARGETS))
    validate_predictions(predictions, labels.ID)
    labels = labels.set_index("ID")
    predictions = predictions.set_index("ID").loc[labels.index]
    for name in ["FILE_FAKE", "VOICE_PRESENT", "MUSIC_PRESENT"]:
        require_binary(labels[name], name)
    voice = labels.VOICE_PRESENT.eq(1)
    music = labels.MUSIC_PRESENT.eq(1)
    require_binary(labels.loc[voice, "VOICE_FAKE"], "Present voice labels")
    require_binary(labels.loc[music, "MUSIC_FAKE"], "Present music labels")
    expected_fake = (voice & labels.VOICE_FAKE.eq(1)) | (music & labels.MUSIC_FAKE.eq(1))
    if not np.array_equal(expected_fake.astype(int), labels.FILE_FAKE.to_numpy()):
        raise ValueError("FILE_FAKE must match the fake status of present components")
    result = {"rows": len(labels), "voice_rows": int(voice.sum()), "music_rows": int(music.sum())}
    for name, mask in [("FILE", np.ones(len(labels), dtype=bool)), ("VOICE", voice), ("MUSIC", music)]:
        result[name.lower() + "_eer"] = eer(
            labels.loc[mask, name + "_FAKE"], predictions.loc[mask, name + "_FAKE_PROB"]
        )
    for name in ["VOICE", "MUSIC"]:
        require_binary(labels[name + "_PRESENT"], name + " presence", both=True)
        result[name.lower() + "_presence_auc"] = float(roc_auc_score(
            labels[name + "_PRESENT"], predictions[name + "_PRESENT_PROB"]
        ))
    result["ads"] = sum(weight * (1 - result[name + "_eer"])
                        for name, weight in [("file", 0.5), ("voice", 0.2), ("music", 0.3)])
    result["cps"] = (result["voice_presence_auc"] + result["music_presence_auc"]) / 2
    result["score"] = 0.9 * result["ads"] + 0.1 * result["cps"]
    return result


def read_csv(path):
    # Preserve IDs such as 0001 and NA literally; pandas otherwise interprets them.
    return pd.read_csv(path, dtype={"ID": str}, keep_default_na=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="Prediction CSV with the official six columns")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--labels", help="Local labeled validation CSV")
    group.add_argument("--expected-ids", help="CSV whose ID column lists all expected files")
    args = parser.parse_args()
    try:
        predictions = read_csv(args.predictions)
        if args.labels:
            result = evaluate(read_csv(args.labels), predictions)
        else:
            expected = read_csv(args.expected_ids) if args.expected_ids else None
            if expected is not None:
                validate_ids(expected)
            validate_predictions(predictions, None if expected is None else expected.ID)
            result = {"valid": True, "rows": len(predictions), "ids_checked": expected is not None}
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, "Validation failed: " + str(error) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
