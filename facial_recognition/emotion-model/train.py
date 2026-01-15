import numpy as np 
import matplotlib.pyplot as plt 
from preprocess import load_fer2013
from model import build_model
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping , ReduceLROnPlateau,ModelCheckpoint,TensorBoard
from tensorflow.keras.optimizers import Adam
import os 
from datetime import datetime



def train_emotion_model():
    np.random.seed(42)
    tf.random.set_seed(42)

    print("Loading FER2013 dataset")
    X,y = load_fer2013("fer2013.csv")
    print(f"Dataset loaded: X shape:{X.shape},y shape:{y.shape}")

    #check class distribution
    unique,counts = np.unique(np.argmax(y,axis=1),return_counts = True)
    print("Class distribution:")
    emotion_labels = ['Angry',"Disgust","Fear","Happy","Sad","Surprise","Neutral"]
    for emotion,count in zip(unique,counts):
        print(f"{emotion_labels[emotion]}:{count}samples ({count/len(y)*100:.1f}%)")

    X_train,X_val,y_train,y_val = train_test_split(
        X,y,
        test_size = 0.2,
        random_state = 42,
        stratify = np.argmax(y,axis=1)

    )
    print(f"Train set: {X_train.shape}, Validation set:{X_val.shape}")


    train_datagen = ImageDataGenerator(
        rotation_range=10,           
        width_shift_range=0.08,      
        height_shift_range=0.08,     
        zoom_range=0.08,             
        shear_range=0.05,            
        horizontal_flip=True,        
        brightness_range=[0.9, 1.1], 
        fill_mode='nearest',
        rescale=1./255
    )
    #validation data
    val_datagen = ImageDataGenerator(rescale = 1./255)

    #create generators
    batch_size = 64
    train_generator = train_datagen.flow(
        X_train,y_train,
        batch_size = batch_size,
        shuffle = True
    )

    val_generator = val_datagen.flow(
        X_val,y_val,
        batch_size = batch_size,
        shuffle = False
    )

    class_totals = np.sum(y_traim,axis=0)
    class_weights = {}
    for i in range(len(class_totals)):
        if class_totals[i]>0:
            class_weights[i] = len(y_train) / (len(class_totals)*class_totals[i])
        else:
            class_weights[i] = 1.0

    print("Class weights for balancing:")
    for i, emotion in enumerate(emotion_labels):
        print(f" {emotion}:{class_weights[i]:.3f}")

    print("\n Building model...")
    model = build_model()

    model.summary()

    os.makedirs("chackpoints",exist_ok=True)
    os.makedirs("logs",exist_ok = True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") 

    callbacks = [
        #save best model
        ModelCheckpoint(
            filepath = f"checkpoints/best_model_{timestamp}.h5",
            monitor = 'val_accuracy',
            save_best_only = True,
            mode = 'max',
            verbose = 1
        ),

        #early stopping
        EarlyStopping(
            monitor = 'val_accuracy',
            patience = 20,
            restore_best_weights = True,
            mode = 'max',
            verbose = 1
        ),

        #learning rate reduction
        ReduceLROnPlateau(
            monitor = 'val_loss',
            factor = 0.5,
            patience = 8,
            min_lr=1e-7,
            verbose=1
        ),

        #tensor board logging
        TenorBoard(
            log_dir = f"logs/{timestamp}",
            histogram_freq = 1,
            write_graph=True,
            write_images = True
        )
    ]

    print("\n Starting training...")

    #calculate steps per epoch
    steps_per_epoch = len(X_train)//batch_size
    validation_steps = len(X_val)//batch_size

    history = model.fit(
        train_genetor,
        steps_per_epoch=steps_per_epoch,
        epochs=150,
        validation_data = val_generator,
        validation_steps = validation_steps,
        callbacks = callbacks,
        class_weight = class_weight,
        verbose = 1
    )

    print("\nEvaluating model...")

    #evaluate on validation set
    val_loss,val_accuracy = model.evaluate(val_generator,verbose=0)
    print(f"Validation Accuracy :{val_accuracy:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")

    model.save(f"emotion_model_v3_{timestamp}.h5")
    print(f"\nModel saved as emotion_model_v3_{timestamp}.h5")

    model.save("emotion_model_latest.h5")
    print("Model also saved as emotion_model_latest.h5")

    plot_training_history(history,timestamp)

    return model,history

def plot_training_history(history,timestamp):
    fig,(ax1,ax2) = plt.subplots(1,2,figsize = (15,5))

    #plot accuracy
    ax1.plot(history.history['accuracy'],label = 'Train Accuracy')
    ax1.plot(history.history['val_accuracy'],label = 'Validation Accuracy')
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True)

    #plot loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(f"training_history_{timestamp}.png", dpi=300, bbox_inches='tight')
    plt.show()

def predict_and_visulaize(model,X_sample,y_sample)       