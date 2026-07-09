import tensorflow_hub as hub

def load_pretrained_model():
    """
    Load the pretrained Universal Sentence Encoder model from TensorFlow Hub.
    """
    print("Loading the pretrained model ...")
    # Load the model from TensorFlow Hub
    embed = hub.load("https://www.kaggle.com/models/google/universal-sentence-encoder/TensorFlow2/large/2")
    print("Pretrained model loaded successfully.")
    return embed