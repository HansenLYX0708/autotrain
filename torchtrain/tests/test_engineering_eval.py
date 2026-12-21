import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from torchtrain.det import trainer


class Detector(torch.nn.Module):
    def forward(self, images):
        return [dict(boxes=torch.tensor([[0., 0., 10., 10.]]), labels=torch.tensor([1]),
                     scores=torch.tensor([0.9])) for _ in images]


class EvaluationTest(unittest.TestCase):
    def test_crowd_empty_and_content_identity(self):
        records = [dict(id=i, annotations=[] if i == 2 else [
            dict(clsid=0, bbox_xyxy=[0,0,10,10], area=100, iscrowd=int(i==3))]) for i in (1,2,3)]
        data = SimpleNamespace(class_names=["scratch"], num_classes=1)
        dataset = SimpleNamespace(records=records)

        def run(pixel):
            batches = [([torch.full((3,10,10),pixel)], [dict(image_id=torch.tensor(i),image_sha256=str(i)*64)]) for i in (1,2,3)]
            with patch.object(trainer, "_make_loader", return_value=batches), \
                    patch.object(trainer.metricmod, "_evaluate_with_pycocotools", return_value=None), \
                    contextlib.redirect_stdout(io.StringIO()) as stream:
                trainer.evaluate(Detector(),dataset,data,torch.device("cpu"),print_detail=False,
                                 checkpoint=dict(modelBytes=123,modelSha256="a"*64))
            return json.loads(stream.getvalue().split("AUTOTRAIN_EVIDENCE ")[1])

        result=run(0.)
        self.assertEqual([result["classes"][0][k] for k in ("tp","fp","fn")],[1,1,0])
        self.assertEqual(result["samples"],3)
        frames={f["image"]:f for f in result["frames"]}
        self.assertEqual(frames[1]["hits"][0]["box"],[0,0,10,10])
        self.assertEqual(frames[2]["hits"],[])
        self.assertEqual(frames[3]["hits"],[])
        self.assertEqual(len(result["errors"]),1)
        self.assertEqual(result["errors"][0]["image"],2)
        self.assertEqual(result["errors"][0]["kind"],"fp")
        self.assertFalse(result["errorsTruncated"])
        self.assertIsNone(result["gpuMiB"])
        self.assertGreater(result["latencyMs"],0)
        self.assertNotEqual(result["datasetSha256"],run(1.)["datasetSha256"])

    def test_low_score_is_missed_even_if_matched_by_coco(self):
        evaluator=trainer.metricmod.CocoDetectionEvaluator(1)
        evaluator.add_ground_truth([dict(id=7,annotations=[
            dict(clsid=0,bbox_xyxy=[3,4,15,20],area=192,iscrowd=0)])])
        evaluator.add_detections([dict(image_id=7,clsid=0,bbox_xyxy=[3,4,15,20],score=.4)])
        errors=[]
        self.assertEqual(evaluator.operating_point(errors=errors),[dict(fn=1,fp=0,tp=0)])
        self.assertEqual(errors,[dict(kind="fn",image=7,category=0,box=[3,4,12,16],instance=0,score=None)])
