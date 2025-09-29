# TorchXRayVision 

## What is it?

A small, focused library for chest X-ray models and utilities intended for code quality review.

 

## Segmentation

This minimal fork does not include pretrained segmentation models. The section is retained to communicate intent only.

```python
# placeholder for segmentation usage
# output = seg_model(image)
# output.shape -> [batch, classes, height, width]
```

![](docs/segmentation-pspnet.png)

## Pathology masks

Masks are available in several datasets and can be accessed via the dataset loaders when `pathology_masks=True`.

```python
# Example usage (placeholder):
# d_rsna = xrv.datasets.RSNA_Pneumonia_Dataset(
#     imgpath="stage_2_train_images_jpg",
#     views=["PA","AP"],
#     pathology_masks=True,
# )
# sample = d_rsna[0]
# mask = sample["pathology_masks"][d_rsna.pathologies.index("Lung Opacity")]
```

![](docs/pathology-mask-rsna2.png)
![](docs/pathology-mask-rsna3.png)
![](docs/pathology-mask-rsna614-da.png)

 



