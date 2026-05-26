import numpy as np
from PIL import Image
import tensorflow as tf

class PsoriasisClassifier:
    def __init__(self, model_path: str):
        print(f"Loading TFLite model from {model_path}...")
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        self.class_names = [
            'Abnormal','Erythrodermic','Guttate','Inverse','Nail',
            'Normal','Not Define','Palm Soles','Plaque',
            'Psoriatic Arthritis','Pustular','Scalp'
        ]
        print("TFLite Model loaded successfully! ✅")

    def preprocess_image(self, image_path: str) -> np.ndarray:
        input_shape = self.input_details[0]['shape']
        height, width = input_shape[1], input_shape[2]
        image = Image.open(image_path).convert('RGB').resize((width, height))
        
        input_dtype = self.input_details[0]['dtype']
        if input_dtype == np.float32:
            image_array = np.array(image, dtype=np.float32) / 255.0
        else:
            image_array = np.array(image, dtype=np.uint8)
            
        return np.expand_dims(image_array, axis=0)

    def predict(self, image_path: str) -> dict:
        preprocessed_image = self.preprocess_image(image_path)
        self.interpreter.set_tensor(self.input_details[0]['index'], preprocessed_image)
        self.interpreter.invoke()
        predictions = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        predicted_class_idx = int(np.argmax(predictions))
        confidence = float(np.max(predictions))
        if self.output_details[0]['dtype'] == np.uint8:
            confidence = confidence / 255.0
            
        return {
            "class": self.class_names[predicted_class_idx],
            "confidence": confidence
        }