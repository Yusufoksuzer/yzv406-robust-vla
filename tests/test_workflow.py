import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from robust_vla.checkpoints import (parse_adapter_arrays, save_vector, load_vector,
                                     paired_vectors, write_json, read_json)
from robust_vla.selection import candidate_grid, shortlist, select
from robust_vla.evaluation import gaps, wilson, paired_stats, summarize, adaptation_check
from robust_vla.cli import main
from unittest.mock import patch


class TestWorkflow(unittest.TestCase):
    def test_adapter_names(self):
        prefix = "base_model.model.language_model.model.layers.0.self_attn.q_proj"
        arrays = {prefix+".lora_A.weight":np.ones((1,2)), prefix+".lora_B.weight":np.ones((3,1))}
        key = prefix.removeprefix("base_model.model.")+".weight"
        result = parse_adapter_arrays(arrays,{"r":1,"lora_alpha":2},{key:(3,2)})
        np.testing.assert_array_equal(result[key], np.full((3,2),2.0))
        with self.assertRaises(ValueError):
            parse_adapter_arrays(arrays,{"r":1,"lora_alpha":2,"use_dora":True},{key:(3,2)})
        with self.assertRaises(ValueError):
            parse_adapter_arrays({**arrays,"action_queries.weight":np.ones((1,2))},{"r":1,"lora_alpha":2},{key:(3,2)})

    def test_cli_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role, vector in [("cam",[1.,2.]),("blur",[2.,-2.])]:
                save_vector(root/f"{role}.npz",{"w":np.array(vector,dtype=np.float32)},{"base_id":"abc","role":role})
            args = ["robust_vla","merge","--cam",str(root/"cam.npz"),"--blur",str(root/"blur.npz"),
                    "--output",str(root/"merged.npz"),"--method","ta"]
            with patch("sys.argv",args):
                main()
            vector, meta = load_vector(root/"merged.npz")
            np.testing.assert_allclose(vector["w"], [3,0])
            self.assertEqual(meta["base_id"],"abc")
            with self.assertRaises(ValueError):
                paired_vectors([root/"blur.npz",root/"cam.npz"])

    def test_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            grid=candidate_grid({"alpha":[.5,1.],"lambda":[1.5],"density":[.5]})
            write_json(root/"grid.json", grid)
            with (root/"offline.csv").open("w",newline="") as f:
                w=csv.writer(f)
                w.writerow(["candidate_id","condition","split","l1"])
                for c in grid:
                    for cond in ("cam","blur"):
                        w.writerow([c["id"],cond,"validation",c["alpha"]])
            shortlist(root/"grid.json",root/"offline.csv",root/"shortlist.json",1)
            selected=read_json(root/"shortlist.json")
            self.assertEqual(len(selected),5)
            with (root/"scores.csv").open("w",newline="") as f:
                w=csv.writer(f)
                w.writerow(["candidate_id","condition","split","sr"])
                for c in selected:
                    for cond in ("cam","blur"):
                        w.writerow([c["id"],cond,"validation",.8])
            select(root/"shortlist.json",root/"scores.csv",root/"selected.json")
            self.assertEqual(len(read_json(root/"selected.json")),5)
            text=(root/"scores.csv").read_text().replace("validation","test")
            (root/"scores.csv").write_text(text)
            with self.assertRaises(ValueError):
                select(root/"shortlist.json",root/"scores.csv",root/"bad.json")

    def test_metrics(self):
        self.assertAlmostEqual(gaps({"clean":.9,"cam":.72,"blur":.81,"cam+blur":.45})["G"],-.198)
        self.assertAlmostEqual(wilson(80,100)["sr"],.8)
        a={("0",str(i)):1 for i in range(20)}
        b={("0",str(i)):int(i<10) for i in range(20)}
        stats=paired_stats(a,b,trials=500)
        self.assertAlmostEqual(stats["difference"],.5)
        self.assertLess(stats["mcnemar_p"],.05)
        self.assertFalse(stats["comparable"])

    def test_rollout_summary_and_adaptation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fields=["model","condition","split","task_id","trial_id","seed","initial_state_id","success"]
            with (root/"eval.csv").open("w",newline="") as fp:
                writer=csv.writer(fp);writer.writerow(fields)
                for model in ("B3","masked_ties"):
                    for condition in ("clean","cam","blur","cam+blur"):
                        for i in range(4):
                            writer.writerow([model,condition,"test","0",i,i,i,int(i<3)])
            result=summarize(root/"eval.csv",root/"metrics.json")
            self.assertEqual(result["gaps"]["B3"]["matched_n_per_condition"],4)
            self.assertEqual(result["paired_vs_b3"]["masked_ties"]["difference"],0)
            with (root/"val.csv").open("w",newline="") as fp:
                writer=csv.writer(fp);writer.writerow(fields)
                for model in ("B1","B2-Camera"):
                    for i in range(20):
                        writer.writerow([model,"cam","validation","0",i,i,i,int(model=="B2-Camera" or i<10)])
            self.assertTrue(adaptation_check(root/"val.csv",root/"adaptation.json")["passed"])


if __name__ == "__main__":
    unittest.main()
