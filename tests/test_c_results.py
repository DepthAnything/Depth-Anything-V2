import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class ResultChecks(unittest.TestCase):
    def test_export_limits_fields_and_checks_consistency(self):
        from tools.flsea.c_results import metrics
        raw = {"per_image":{"abs_rel":0.2,"rmse":0.5,"d1":0.8,"debug":"private"},
               "env":{"host":"private"},"ckpt":"private","split":"test","max_depth":40.,
               "min_depth":0.001,"align":"lsq_disp","pred_type":"disparity","preset":"flsea",
               "num_images":1520,"num_images_with_valid_px":1520,"input_size":392}
        result = metrics(raw,"test")
        self.assertNotIn("private",str(result))
        for key,value in (("max_depth",20.),("align","none"),("split","val"),
                          ("num_images",50),("input_size",518),("pred_type","depth")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                metrics({**raw,key:value},"test")

    def test_paired_deltas_are_pseudo_minus_control(self):
        from tools.flsea.c_results import compare
        rows = [{"seed":s,"method":m,"test":{"abs_rel":a,"rmse":a*2,"d1":1-a}}
                for s,m,a in [(0,"L",.2),(1,"L",.4),(0,"L+U",.15),(1,"L+U",.36)]]
        result = compare(rows,"test")
        self.assertAlmostEqual(result["mean_delta"]["abs_rel"],-.045)
        self.assertAlmostEqual(result["mean_delta"]["d1"],.045)
        self.assertAlmostEqual(result["delta_by_seed"]["0"]["abs_rel"],-.05)
        self.assertAlmostEqual(result["delta_by_seed"]["1"]["d1"],.04)
        with self.assertRaises(ValueError):
            compare(rows[1:],"test")

    def test_team_log_checks_scores_and_excludes_private_fields(self):
        from tools.flsea import c_results
        from tools.flsea.c_study import experiment, select
        from training.config import load_config

        with TemporaryDirectory() as tmp, patch.object(c_results, "OUT", Path(tmp)):
            root = Path(tmp)
            choices, log = [], []
            for seed in (0, 1):
                for mixed in (False, True):
                    name, path, overrides = experiment(seed, mixed)
                    cfg = load_config(path, overrides)
                    folder = root / name
                    (folder / "ckpt").mkdir(parents=True)
                    (folder / "ckpt/best.pth").write_bytes(name.encode())
                    dest = folder / "final_test"
                    dest.mkdir()
                    (dest / "config.json").write_text(json.dumps(cfg))
                    if name == "C_L20_s0":
                        cfg["data"].pop("pseudo_dir")
                    (folder / "config.json").write_text(json.dumps(cfg))
                    (folder / "train_log.jsonl").write_text(json.dumps(
                        dict(step=11255, loss=.3, pseudo_fraction=.8 if mixed else 0)))
                    if mixed:
                        cache = root / f"C_pseudo_s{seed}"
                        cache.mkdir()
                        (cache / "complete.json").write_text(json.dumps(dict(count=14411, seed=seed)))
                    vals = [dict(step=(i+1)*2251, epoch=i, abs_rel=a, rmse=.25, d1=.8)
                            for i,a in enumerate([.22,.21,.19,.2,.23])]
                    (folder / "val_log.jsonl").write_text("".join(json.dumps(v)+"\n" for v in vals))
                    (folder / "summary.json").write_text(json.dumps(dict(best_val=vals[2])))
                    choices.append(select(folder))
                    raw = dict(split="test", min_depth=.001, max_depth=40, input_size=392,
                               pred_type="disparity", align="lsq_disp", preset="flsea",
                               num_images=1520, num_images_with_valid_px=1519,
                               per_image=vals[0], env={"host":"private-host"})
                    (dest / "metrics.json").write_text(json.dumps(raw))
                    log.append(dict(date="2026-12-13", owner="C", exp_name=name, seed=seed,
                                    val_abs_rel=.19, val_rmse=.25, val_d1=.8, best_epoch=2,
                                    host="private-host", best_ckpt="private-location", note="private-note"))
            (root / "C_selection.json").write_text(json.dumps(choices))

            def write_log():
                with (root / "experiment_log.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=log[0].keys())
                    writer.writeheader()
                    writer.writerows(log)

            write_log()
            out = root / "public"
            with patch("builtins.print"):
                c_results.export(out)
            with (out / "experiments.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual((row["date"], row["owner"]), ("2026-12-13", "C"))
                self.assertEqual(row["epoch_1_based"], "3")
                self.assertEqual(row["val_rmse_m"], "0.25")
                self.assertEqual(row["test_scored"], "1519")
                self.assertTrue(row["config"].startswith("configs/train/c_l20"))
                self.assertIn("AbsRel", row["observation"])
                self.assertTrue(row["checkpoint"].startswith("outputs/C_"))
            for file in out.iterdir():
                self.assertNotIn("private-", file.read_text(encoding="utf-8"))
                self.assertNotIn(str(root), file.read_text(encoding="utf-8"))
            log[0]["val_abs_rel"] = .25
            write_log()
            with self.assertRaises(ValueError):
                c_results.export(out)
            log[0]["val_abs_rel"] = .19
            write_log()
            (dest / "config.json").write_text("{}")
            with self.assertRaises(ValueError):
                c_results.export(out)
