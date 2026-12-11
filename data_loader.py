from pathlib import Path
import csv
import json
import numpy as np
from settings import class_info


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class FishDataset:
    def __init__(self, project_root):
        self.root = Path(project_root)
        self.rows = read_csv(
            self.root
            / "\u539f\u59cb\u6750\u6599/\u5212\u5206\u4e0e\u914d\u5bf9/\u6837\u672c\u4e0e\u914d\u5bf9.csv"
        )
        plan = json.loads(
            (
                self.root
                / "\u539f\u59cb\u6750\u6599/\u5212\u5206\u4e0e\u914d\u5bf9/\u6d4b\u8bd5case\u5212\u5206.json"
            ).read_text(encoding="utf-8-sig")
        )
        self.plan = {key: plan[key] for key in ("train", "val", "test")}
        self.lookup = {r["pair_id"]: i for i, r in enumerate(self.rows)}
        if len(self.lookup) != len(self.rows):
            raise ValueError("Duplicate paired sample IDs.")
        raw = np.load(
            self.root
            / "\u539f\u59cb\u6750\u6599/\u89e6\u89c9\u8f93\u5165\u6570\u636e/tactile_raw_point_arrays_v2.npz"
        )
        ids = {str(f): i for i, f in enumerate(raw["fish_ids"])}
        self.points = raw["point_features"][[ids[r["tactile_fish_id"]] for r in self.rows]].astype(
            np.float32
        )
        raw.close()
        gf = {
            r["fish_id"]: r
            for r in read_csv(
                self.root
                / "\u539f\u59cb\u6750\u6599/\u89e6\u89c9\u8f93\u5165\u6570\u636e/tactile_raw_features_v2.csv"
            )
        }
        cols = ["fx_resultant_N", "fy_resultant_N", "fz_resultant_N", "resultant_norm_N"]
        self.glob = np.asarray(
            [[float(gf[r["tactile_fish_id"]][c]) for c in cols] for r in self.rows],
            dtype=np.float32,
        )
        if sorted(i for part in self.plan.values() for i in part) != list(range(len(self.rows))):
            raise ValueError("Fixed split indices do not match the pairing manifest.")
        for key in ("source_photo_group", "tactile_fish_group"):
            groups = [
                {self.rows[i][key] for i in self.plan[part]} for part in ("train", "val", "test")
            ]
            if any(not groups[a].isdisjoint(groups[b]) for a, b in ((0, 1), (0, 2), (1, 2))):
                raise ValueError(f"{key} overlaps across fixed split subsets.")
        self.split_by_index = {i: part for part, indices in self.plan.items() for i in indices}

    def get(self, sample_id):
        if sample_id not in self.lookup:
            raise ValueError(
                f"Sample not found: {sample_id}. Use a valid sample ID; arbitrary file paths are not accepted."
            )
        index = self.lookup[sample_id]
        row = self.rows[index]
        path = (self.root / row["vision_image_path"]).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("The image path is outside the project directory.")
        return {
            "index": index,
            "sample_id": sample_id,
            "image_path": path,
            "points": self.points[index],
            "glob": self.glob[index],
            "dataset_split": self.split_by_index[index],
            "true_index": int(row["label"]),
        }

    def list_samples(self, class_id=None, limit=30):
        rows = (
            self.rows
            if class_id is None
            else [r for r in self.rows if int(r["label"]) + 1 == int(class_id)]
        )
        return {
            "total": len(rows),
            "samples": [
                {"sample_id": r["pair_id"], **class_info(int(r["label"]))}
                for r in rows[: max(1, min(int(limit), 50))]
            ],
        }
