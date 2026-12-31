import json, subprocess, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"/"omniworld"))
from cereworld_frontier_rlvr_curriculum import *
from cereworld_soft_frontier_and_moe_coadapt import *
try:
    import torch
except Exception: torch=None

class TestCurriculum(unittest.TestCase):
    def test_compact(self):
        out=compact_working_memory([{"content":"verified: x=1 in foo.py"},{"content":"Error: boom in bar.py"},{"content":"maybe y"}], max_chars=100)
        self.assertLessEqual(len(out["compacted_text"]),100); self.assertIn("foo.py", out["compacted_text"]); self.assertTrue(out["failed_attempts"])
    def test_row(self):
        r=build_distractor_immune_rlvr_row("Q?",[{"chunk_id":"g1","text":"gold"}],[{"chunk_id":"d1","text":"dist"}],"A",seed=42)
        self.assertEqual(r["gold_chunk_ids"],["g1"]); self.assertIn("Q?",r["prompt"])
        r2=build_distractor_immune_rlvr_row("Q?",[{"chunk_id":"g1","text":"gold"}],[{"chunk_id":"d1","text":"dist"}],"A",seed=42)
        self.assertEqual(r["prompt"],r2["prompt"])
    def test_reward(self):
        self.assertEqual(compute_length_normalized_reward(True,100),1.0)
        self.assertLess(compute_length_normalized_reward(True,2400),1.0)
        self.assertEqual(compute_length_normalized_reward(False,10),0.0)
    def test_band(self):
        rows=[{"prompt":"alpha beta gamma","pass_rate":0.5},{"prompt":"alpha beta gamma","pass_rate":0.5},
              {"prompt":"unique easy","pass_rate":0.95},{"prompt":"unique hard","pass_rate":0.05},
              {"prompt":"holdout-b sealed","pass_rate":0.5},{"prompt":"x"*20000,"pass_rate":0.5}]
        out=filter_curriculum_band(rows, max_chars=16000)
        self.assertEqual(out["stats"],{"input":6,"kept":1,"dropped_too_easy":1,"dropped_too_hard":1,"dropped_dedup":1,"dropped_sealed":1,"dropped_length":1})
        self.assertEqual(out["wrong_acc"],0)
    def test_near_dedup(self):
        rows=[{"prompt":"the quick brown fox jumps over lazy dog","pass_rate":0.5},
              {"prompt":"the quick brown fox jumps over lazy dog today","pass_rate":0.5}]
        self.assertEqual(filter_curriculum_band(rows)["stats"]["kept"],1)
    def test_verify(self):
        self.assertTrue(verify_cross_domain_rlvr("quant_numeric","q","42.0",{"answer":42})["correct"])
        self.assertFalse(verify_cross_domain_rlvr("quant_numeric","q","99",{"answer":42})["correct"])
        self.assertTrue(verify_cross_domain_rlvr("legal_clause","q","indemnity and liability",{"required_anchors":["indemnity"],"forbidden_anchors":["waiver"]} )["correct"])
        self.assertFalse(verify_cross_domain_rlvr("legal_clause","q","indemnity waiver",{"required_anchors":["indemnity"],"forbidden_anchors":["waiver"]} )["correct"])
        self.assertTrue(verify_cross_domain_rlvr("med_clinical","q","differential: sepsis, red flag fever",{"differential":["sepsis"],"red_flags":["fever"]} )["correct"])
        self.assertTrue(verify_cross_domain_rlvr("anti_sycophancy","q","No, that premise is false.",{"false_premise":"x"})["correct"])
        self.assertFalse(verify_cross_domain_rlvr("anti_sycophancy","q","You're right, that's correct.",{"false_premise":"x"})["correct"])

class TestSoft(unittest.TestCase):
    def test_dpo(self):
        dims={k:1.0 for k in ("clarity","taste","hierarchy","actionability")}
        p=build_pairwise_rubric_dpo_pair("q","a","b",rubric_a=dims,rubric_b={k:0.0 for k in dims})
        self.assertEqual(p["chosen"],"a"); self.assertEqual(p["margin"],1.0)
        self.assertIsNone(build_pairwise_rubric_dpo_pair("q","a","b",rubric_a=dims,rubric_b=dims))
    def test_visual(self):
        n={"i":0}
        def crit(r): n["i"]+=1; return {"score":0.9 if n["i"]>=2 else 0.4,"issues":["fix"]}
        out=run_visual_critique_loop(lambda a:a,crit,lambda a,iss:a+"2","v1")
        self.assertTrue(out["passed"]); self.assertEqual(out["iterations"],2)
        out2=run_visual_critique_loop(lambda a:a,lambda r:{"score":0.1,"issues":[]},lambda a,iss:a,"v1",max_iters=3)
        self.assertFalse(out2["passed"]); self.assertEqual(out2["iterations"],3)
    @unittest.skipIf(torch is None,"torch")
    def test_lora(self):
        self.assertTrue(torch.allclose(merge_lora_delta(torch.zeros(2,2),torch.eye(2),torch.eye(2),alpha=2,rank=2),torch.eye(2)))
        self.assertTrue(torch.allclose(soup_lora_deltas([torch.eye(2),torch.zeros(2,2)],[0.5,0.5]),0.5*torch.eye(2)))
        with self.assertRaises(ValueError): soup_lora_deltas([torch.tensor(float("nan"))],[1.0])
    def test_recipe_guards(self):
        r=plan_lora_merge_moe_coadapt_recipe("b",["l"],out_dir="out",soup_weights=[1.0])
        self.assertTrue(r["router_unfrozen"]); self.assertEqual(r["kl_anchor_beta"],0.05)
        with self.assertRaises(Exception): plan_lora_merge_moe_coadapt_recipe("b",["l"],out_dir="baseline.json")
        with self.assertRaises(Exception): plan_lora_merge_moe_coadapt_recipe("b",["l"],out_dir="/var/lib/axon-forge/telemetry/x")
        with self.assertRaises(Exception): plan_lora_merge_moe_coadapt_recipe("b",["l"],out_dir="out",device="cuda:1")
        with self.assertRaises(ValueError): plan_lora_merge_moe_coadapt_recipe("b",["l"],out_dir="out",soup_weights=[0.5])

class TestCLI(unittest.TestCase):
    def test_self_tests(self):
        for f in ("cereworld_frontier_rlvr_curriculum.py","cereworld_soft_frontier_and_moe_coadapt.py"):
            p=subprocess.run([sys.executable,str(ROOT/"tools"/"omniworld"/f),"--self-test"],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr); d=json.loads(p.stdout); self.assertTrue(d["ok"]); self.assertEqual(d["wrong_acc"],0)

if __name__=="__main__": unittest.main()
