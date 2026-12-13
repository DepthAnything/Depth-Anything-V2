import unittest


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
        with self.assertRaises(ValueError):
            compare(rows[1:],"test")
