# Activity Classification using Motion History Images

![Workflow diagram](media/workflow.svg)

This repository contains the implementation and experiments for the project “Activity Classification using Motion History Images (MHI)”. The project explores a lightweight approach to human activity recognition by extracting temporal features (MHI and MEI) from video frames and classifying them using traditional machine learning models such as KNN, SVM, and Random Forest. It includes scripts for feature generation, model training, evaluation, and reproduction of results discussed in the accompanying report. The experiments use the KTH human action dataset — place the extracted KTH videos under the `input_videos/` directory with one folder per class (for example `input_videos/boxing/`, `input_videos/walking/`, etc.), which is the structure expected by the scripts.

## How to run the code

Follow the steps below to run the code:

1. Create the conda environment using the `environment.yml` file:

```bash
conda env create -f environment.yml
```

2. Activate the conda environment:

```bash
conda activate cv_proj
```

3. Prepare the dataset. Inside `input_videos` folder, extract the [KTH dataset](https://www.csc.kth.se/cvap/actions/) in a way that each class is in a separate folder. The folder structure should look like this:

```txt
input_videos/
├── boxing
│   ├── person01_boxing_d1_uncomp.avi
...
├── walking
│   ├── person01_walking_d1_uncomp.avi
...
├── running
...
```

4. `cd` to `src` directory, then run the `experiment.py` script. The script will extract the features from the videos and run the experiments. The experiment images will be saved in the `output_images` folder, whereas temporary data will be saved in the `localdata` folder. The code will run about less than 3 minutes until completion.

```bash
cd src
python experiment.py
```

## Other Notes

The code is tested on Windows 11 and Ubuntu 20.04. The environment file is generated using the following command:

```bash
conda env export --no-builds --from-history > environment.yaml
```
