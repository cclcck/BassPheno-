# BassPheno

BassPheno is a research assistant for identifying aquaculture categories in largemouth bass. It combines local model inference and feature attribution with a conversational interface. An image alone uses ConvNeXt-Tiny. A paired image and fingerpad force record use BassVP-Net, which concatenates ConvNeXt-Tiny and PointNet features before MLP classification.

## Run locally

1. Create a Python 3.12 environment and run `python -m pip install -r requirements.txt`.
2. Set `project_root` in `config.json` to the root of the original fixed-split data tree. This is the directory that contains the pairing manifest, the fixed-case split, the force arrays and feature CSV, and the paths to the paired images. You can also set `BASSPHENO_DATA_ROOT`. The defaults use `data/` relative to this checkout. The original data tree and its index order are needed to reproduce the predictions and the training-mean attribution reference.
3. Place the original `visual.pt`, `pointnet.pt`, and `concat_mlp.pt` files in `bassvp_weights/`, or set `BASSPHENO_WEIGHTS_DIR` to their directory. Use the trusted original checkpoints. The PointNet file contains NumPy normalization arrays and is loaded with PyTorch's full checkpoint loader.
4. Run `python app.py`. On Windows, `python start_share.py` is the existing sharing entry point.
5. Enter the Chat Completions-compatible HTTPS base URL, API key, and model ID in the startup form. The provider needs tool calling and streaming.

The source package leaves the dataset and weights as local dependencies. The web form uses session-specific API settings. Local analysis records are written to the configured output folder, which defaults to `runs/`. The command-line sample analysis runs locally with `python run_analysis.py SAMPLE_ID`.

## Paired inputs and results

Attach one fish photo and a matching fingerpad force document for paired inference. The upload parser accepts Excel, CSV, TSV, TXT, JSON, PDF, and DOCX. Column order and case can vary. Provide all 25 identified sensing points and a separately measured overall force row. Use matching filename stems or a matching JSON sample ID. See [pressure import](PRESSURE_IMPORT_UPDATE.md) and the [JSON template](templates/pressure_template.json).

Inference and attribution run locally. The language model receives structured evidence for explanation and follow-up. The interface shows the original image, Grad-CAM, and the available force attributions.

## Verification

Run `python -m unittest -v` from the project directory. Install `reportlab` for the PDF fixture tests. The full model tests also use `fixed_split_predictions.npz` from the original weight directory. API tests use mock responses. The application source includes the inference architecture and checkpoint-loading code for the deployed models.

