# Copyright (c) Tencent Inc. All rights reserved.
from typing import Callable, List, Optional, Tuple, Union
import torch
import torch.nn as nn
from torch import Tensor
from mmdet.structures import OptSampleList, SampleList
from mmyolo.models.detectors import YOLODetector
from mmyolo.registry import MODELS
from mmengine.structures import InstanceData


@MODELS.register_module()
class YOLOWorldDetector(YOLODetector):
    """Implementation of YOLOW Series"""
    def __init__(self,
                 *args,
                 mm_neck: bool = False,
                 num_train_classes=80,
                 num_test_classes=80,
                 **kwargs) -> None:
        self.mm_neck = mm_neck
        self.num_train_classes = num_train_classes
        self.num_test_classes = num_test_classes
        self.vlps_pre_filter_hook: Optional[
            Callable[[torch.Tensor], Tuple[bool, Optional[dict]]]
        ] = None
        super().__init__(*args, **kwargs)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        self.bbox_head.num_classes = self.num_train_classes
        img_feats, txt_feats, txt_masks = self.extract_feat(
            batch_inputs, batch_data_samples)
        losses = self.bbox_head.loss(img_feats, txt_feats, txt_masks,
                                     batch_data_samples)
        return losses

    def register_pre_filter_hook(
            self, hook: Optional[Callable[[torch.Tensor], Tuple[bool, Optional[dict]]]]) -> None:
        """Register a pre-filter hook used by VLPS to skip samples."""

        self.vlps_pre_filter_hook = hook

    def _empty_instance(self, device: torch.device) -> InstanceData:
        empty = InstanceData()
        empty.bboxes = torch.zeros((0, 4), device=device)
        empty.scores = torch.zeros((0,), device=device)
        empty.labels = torch.zeros((0,), dtype=torch.long, device=device)
        return empty

    def _core_predict(
        self,
        batch_inputs,
        batch_data_samples,
        rescale: bool,
    ) -> List[InstanceData]:
        img_feats, txt_feats, txt_masks = self.extract_feat(
            batch_inputs, batch_data_samples)
        self.bbox_head.num_classes = txt_feats[0].shape[0]
        return self.bbox_head.predict(img_feats, txt_feats, txt_masks,
                                      batch_data_samples, rescale=rescale)

    def _run_with_prefilter(
        self,
        batch_inputs,
        batch_data_samples,
        rescale: bool,
    ) -> Tuple[List[InstanceData], Optional[List[bool]], Optional[List[dict]]]:
        hook = self.vlps_pre_filter_hook
        if hook is None:
            results = self._core_predict(batch_inputs, batch_data_samples, rescale)
            return results, None, None

        if isinstance(batch_inputs, torch.Tensor):
            num_samples = batch_inputs.shape[0]

            def get_tensor(idx: int) -> torch.Tensor:
                return batch_inputs[idx:idx + 1]

            def gather(indices: List[int]):
                return batch_inputs[indices]

            device = batch_inputs.device
        elif isinstance(batch_inputs, (list, tuple)):
            num_samples = len(batch_inputs)

            def get_tensor(idx: int) -> torch.Tensor:
                sample = batch_inputs[idx]
                return sample.unsqueeze(0) if sample.dim() == 3 else sample

            def gather(indices: List[int]):
                return [batch_inputs[i] for i in indices]

            device = batch_inputs[0].device
        else:
            raise TypeError('Unsupported batch input type for pre-filter.')

        keep_flags: List[bool] = []
        metas: List[dict] = []
        kept_indices: List[int] = []
        for idx in range(num_samples):
            sample = get_tensor(idx).to(device)
            keep, meta = hook(sample)
            keep_bool = bool(keep)
            keep_flags.append(keep_bool)
            metas.append(meta)
            if keep_bool:
                kept_indices.append(idx)

        if all(keep_flags):
            results = self._core_predict(batch_inputs, batch_data_samples,
                                         rescale)
            return results, keep_flags, metas

        subset_results: List[InstanceData] = []
        if kept_indices:
            filtered_inputs = gather(kept_indices)
            if isinstance(batch_data_samples, (list, tuple)):
                filtered_samples = [batch_data_samples[i] for i in kept_indices]
            else:
                filtered_samples = batch_data_samples
            subset_results = self._core_predict(filtered_inputs,
                                                filtered_samples,
                                                rescale)
            if not isinstance(subset_results, list):
                subset_results = list(subset_results)

        merged: List[InstanceData] = []
        kept_iter = iter(subset_results)
        for keep in keep_flags:
            if keep:
                merged.append(next(kept_iter))
            else:
                merged.append(self._empty_instance(device))
        return merged, keep_flags, metas

    def _update_prefilter_meta(
            self,
            batch_data_samples,
            keep_flags: Optional[List[bool]],
            metas: Optional[List[dict]]) -> None:
        if keep_flags is None or metas is None:
            return
        if not isinstance(batch_data_samples, list):
            return
        for idx, data_sample in enumerate(batch_data_samples):
            meta = {'vlps_keep': keep_flags[idx],
                    'vlps_prefilter_meta': metas[idx]}
            if hasattr(data_sample, 'set_metainfo'):
                existing = dict(getattr(data_sample, 'metainfo', {}))
                existing.update(meta)
                data_sample.set_metainfo(existing)
            else:
                for key, value in meta.items():
                    setattr(data_sample, key, value)

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results with optional VLPS pre-filter."""

        results_list, keep_flags, metas = self._run_with_prefilter(
            batch_inputs, batch_data_samples, rescale)
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        self._update_prefilter_meta(batch_data_samples, keep_flags, metas)
        return batch_data_samples

    def reparameterize(self, texts: List[List[str]]) -> None:
        # encode text embeddings into the detector
        self.texts = texts
        self.text_feats, None = self.backbone.forward_text(texts)

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """
        img_feats, txt_feats, txt_masks = self.extract_feat(
            batch_inputs, batch_data_samples)
        results = self.bbox_head.forward(img_feats, txt_feats, txt_masks)
        return results

    def extract_feat(
            self, batch_inputs: Tensor,
            batch_data_samples: SampleList) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features."""
        txt_feats = None
        if batch_data_samples is None:
            texts = self.texts
            txt_feats = self.text_feats
        elif isinstance(batch_data_samples,
                        dict) and 'texts' in batch_data_samples:
            texts = batch_data_samples['texts']
        elif isinstance(batch_data_samples, list) and hasattr(
                batch_data_samples[0], 'texts'):
            texts = [data_sample.texts for data_sample in batch_data_samples]
        elif hasattr(self, 'text_feats'):
            texts = self.texts
            txt_feats = self.text_feats
        else:
            raise TypeError('batch_data_samples should be dict or list.')
        if txt_feats is not None:
            # forward image only
            img_feats = self.backbone.forward_image(batch_inputs)
        else:
            img_feats, (txt_feats,
                        txt_masks) = self.backbone(batch_inputs, texts)
        if self.with_neck:
            if self.mm_neck:
                img_feats = self.neck(img_feats, txt_feats)
            else:
                img_feats = self.neck(img_feats)
        return img_feats, txt_feats, txt_masks


@MODELS.register_module()
class SimpleYOLOWorldDetector(YOLODetector):
    """Implementation of YOLO World Series"""
    def __init__(self,
                 *args,
                 mm_neck: bool = False,
                 num_train_classes=80,
                 num_test_classes=80,
                 prompt_dim=512,
                 num_prompts=80,
                 embedding_path='',
                 reparameterized=False,
                 freeze_prompt=False,
                 use_mlp_adapter=False,
                 **kwargs) -> None:
        self.mm_neck = mm_neck
        self.num_training_classes = num_train_classes
        self.num_test_classes = num_test_classes
        self.prompt_dim = prompt_dim
        self.num_prompts = num_prompts
        self.reparameterized = reparameterized
        self.freeze_prompt = freeze_prompt
        self.use_mlp_adapter = use_mlp_adapter
        super().__init__(*args, **kwargs)

        if not self.reparameterized:
            if len(embedding_path) > 0:
                import numpy as np
                self.embeddings = torch.nn.Parameter(
                    torch.from_numpy(np.load(embedding_path)).float())
            else:
                # random init
                embeddings = nn.functional.normalize(torch.randn(
                    (num_prompts, prompt_dim)),
                                                     dim=-1)
                self.embeddings = nn.Parameter(embeddings)

            if self.freeze_prompt:
                self.embeddings.requires_grad = False
            else:
                self.embeddings.requires_grad = True

            if use_mlp_adapter:
                self.adapter = nn.Sequential(
                    nn.Linear(prompt_dim, prompt_dim * 2), nn.ReLU(True),
                    nn.Linear(prompt_dim * 2, prompt_dim))
            else:
                self.adapter = None

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        self.bbox_head.num_classes = self.num_training_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        if self.reparameterized:
            losses = self.bbox_head.loss(img_feats, batch_data_samples)
        else:
            losses = self.bbox_head.loss(img_feats, txt_feats,
                                         batch_data_samples)
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        return super().predict(batch_inputs, batch_data_samples, rescale)

    def _core_predict(
        self,
        batch_inputs,
        batch_data_samples,
        rescale: bool,
    ) -> List[InstanceData]:
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)

        self.bbox_head.num_classes = self.num_test_classes
        if self.reparameterized:
            return self.bbox_head.predict(img_feats,
                                          batch_data_samples,
                                          rescale=rescale)
        return self.bbox_head.predict(img_feats,
                                      txt_feats,
                                      batch_data_samples,
                                      rescale=rescale)

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        if self.reparameterized:
            results = self.bbox_head.forward(img_feats)
        else:
            results = self.bbox_head.forward(img_feats, txt_feats)
        return results

    def extract_feat(
            self, batch_inputs: Tensor,
            batch_data_samples: SampleList) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features."""
        # only image features
        img_feats, _ = self.backbone(batch_inputs, None)

        if not self.reparameterized:
            # use embeddings
            txt_feats = self.embeddings[None]
            if self.adapter is not None:
                txt_feats = self.adapter(txt_feats) + txt_feats
                txt_feats = nn.functional.normalize(txt_feats, dim=-1, p=2)
            txt_feats = txt_feats.repeat(img_feats[0].shape[0], 1, 1)
        else:
            txt_feats = None
        if self.with_neck:
            if self.mm_neck:
                img_feats = self.neck(img_feats, txt_feats)
            else:
                img_feats = self.neck(img_feats)
        return img_feats, txt_feats
