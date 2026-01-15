import pandas as pd 
import numpy as np 
from tensorflow.keras.utils import to_categorical 

def load_fer2013(path):
    data = pd.read_csv(path)

    pixels = data['pixels'].tolist()
    images = []

    for p in pixels:
        img = np.array(p.split(),dtype='float32')
        img = img.reshape(48,48,1)
        images.append(img)

    x = np.array(images)/255.0
    y = to_categorical(data['emotion'],num_classes = 7)

    return x,y
