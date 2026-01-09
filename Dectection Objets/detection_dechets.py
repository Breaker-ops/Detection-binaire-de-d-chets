import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path="waste_model_optimized.tflite")
interpreter.allocate_tensors()