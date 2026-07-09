# Universal Sentence Encoder

Implementing the work done in the Universal Sentence Encoder.

The following steps was followed to show result by the Universal Sentence Encoder:

1. Doing the STS (Semantic Textual Similarity) task using the pre-trained enocder from https://www.kaggle.com/models/google/universal-sentence-encoder/TensorFlow2/large/2 and testing on a list of sentences mentioned in the paper.
2. Implementing the USE using DAN architecture.
3. Implementing the USE using Transformer architecture.

# 1 Semantic Textual Similarity With Pre-trained model

The model is loaded from the source: `https://www.kaggle.com/models/google/universal-sentence-encoder/TensorFlow2/large/2`

## Result
To view the result of the STS test, open the file: `heatmap_paper_pretrained_encoder.png`

## Usage
To run the test and show the result using `plt.show()` run the following command:
```
python3 test_PreTrained_USD.py
```
Note: the interactive window of plt may not show because of dev container, so a file is saved as well with the name: `heatmap_paper_pretrained_encoder.png`



# 2 Semantic Textual Similarity With DAN model

## Result
To view the result of the STS test, open the file: `heatmap_dan_encoder.png`

## Usage
To run the test and show the result using `plt.show()` run the following command:
```
python3 test_DAN_STS.py
```
Note: the interactive window of plt may not show because of dev container, so a file is saved as well with the name: `test_DAN_STS.py`

## Training
Note: Even though the dataset is not large, training requires cpu and memory resources, it faces issues with segmentation faults within the dev container.

To train the model using the STS-b dataset from the source: `https://huggingface.co/datasets/mteb/stsbenchmark-sts`

Using the following command:
```
python3 train_save_DAN.py
```

# 3 Semantic Textual Similarity With Transfer model

## Result
To view the result of the STS test, open the file: `heatmap_transformer_encoder.png`

## Usage
To run the test and show the result using `plt.show()` run the following command:
```
python3 test_Transformer_STS.py
```
Note: the interactive window of plt may not show because of dev container, so a file is saved as well with the name: `test_DAN_STS.py`

## Training
Note: Even though the dataset is not large, training requires cpu and memory resources, it faces issues with segmentation faults within the dev container.

To train the model using the STS-b dataset from the source: `https://huggingface.co/datasets/mteb/stsbenchmark-sts`

Using the following command:
```
python3 train_save_Transformer.py
```
