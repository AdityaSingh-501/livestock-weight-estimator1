## Model & Training Notes

The demo uses a feature-based lightweight MLP regressor. Recommended steps:
1. Collect images, segmentation masks and ground-truth weights (kg).
2. Use `backend/app/feature_extractor.py` to compute geometric features from masks.
3. Train an MLP or an end-to-end CNN on image->weight mapping.
4. Save model state dict to `model/weight_predictor_example.pt` or change path in `backend/app/models.py`.
