import numpy as np 
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.dataset import mnist 
from tensorflow.keras.layers import Dense , Conv2D , MaxPool2D , Flatten 
from tensorflow.keras.utils import to_categoriacal
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.matrix import confusion_matrix , ConfusionMatrixDisplay

# // load mnist dataset 

(x,x_train)