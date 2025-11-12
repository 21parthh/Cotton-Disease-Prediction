




import tensorflow as tf

tf.__version__

tf.test.is_built_with_cuda()

tf.test.is_gpu_available(cuda_only=False, min_cuda_compute_capability=None)

tf.config.list_physical_devices('GPU')

len(tf.config.experimental.list_physical_devices('GPU'))

tf.config.experimental.list_physical_devices('GPU')


from tensorflow._api.v2.compat.v1 import ConfigProto
from tensorflow._api.v2.compat.v1 import InteractiveSession

config = ConfigProto()
config.gpu_options.per_process_gpu_memory_fraction = 0.5
config.gpu_options.allow_growth = True
session = InteractiveSession(config=config)



from tensorflow.keras.layers import Input, Lambda, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.applications.resnet50 import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from glob import glob

IMAGE_SIZE = [224, 224]

train_path = 'dataset/train'
valid_path = 'dataset/test'

resnet = ResNet50(input_shape=IMAGE_SIZE + [3], weights='imagenet', include_top=False)

for layer in resnet.layers:
    layer.trainable = False

total_no_of_classes = glob('dataset/train/*')

x = Flatten()(resnet.output)

output_layer = Dense(len(total_no_of_classes), activation='softmax')(x)

resnet_model = Model(inputs=resnet.input, outputs=output_layer)

resnet_model.summary()

resnet_model.compile(
    loss='categorical_crossentropy',
  optimizer='adam',
  metrics=['accuracy'])

from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(rescale = 1./255,
                                   shear_range = 0.2,
                                   zoom_range = 0.2,
                                   horizontal_flip = True)

test_datagen = ImageDataGenerator(rescale = 1./255)

training_set = train_datagen.flow_from_directory('dataset/train',
                                                 target_size = (224, 224),
                                                 batch_size = 32,
                                                 class_mode = 'categorical')

test_set = test_datagen.flow_from_directory('dataset/test',
                                            target_size = (224, 224),
                                            batch_size = 32,
                                            class_mode = 'categorical')

result = resnet_model.fit(
  training_set,
  validation_data=test_set,
  epochs=20,
  steps_per_epoch=len(training_set),
  validation_steps=len(test_set)
)

import matplotlib.pyplot as plt

plt.plot(result.history['loss'], label='train loss')
plt.plot(result.history['val_loss'], label='val loss')
plt.legend()
plt.show()
plt.savefig('LossVal_loss')

plt.plot(result.history['accuracy'], label='train acc')
plt.plot(result.history['val_accuracy'], label='val acc')
plt.legend()
plt.show()
plt.savefig('AccVal_acc')

resnet_model.save('resnet50_model.h5')

predict_new = resnet_model.predict(test_set)

predict_new

import numpy as np
predict_new = np.argmax(predict_new, axis=1)
predict_new

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

model=load_model('resnet50_model.h5')

new_image = image.load_img('dataset/test/fresh cotton leaf/d (378).jpg',target_size=(224,224))

new_image_array = image.img_to_array(new_image)

new_image_array.shape

new_image_array=new_image_array/255

import numpy as np
new_image_array=np.expand_dims(new_image_array,axis=0)
new_image_array_with_new_added_dim =preprocess_input(new_image_array)
new_image_array_with_new_added_dim.shape

model.predict(new_image_array_with_new_added_dim)

maxVoter=np.argmax(model.predict(new_image_array_with_new_added_dim), axis=1)

maxVoter==2

'''
Error's come accrossed:

1. ImportError: Could not import PIL.Image. The use of `load_img` requires PIL.
solution: pip install --upgrade keras numpy pandas sklearn pillow (https://github.com/asataniAIR/Image_DL_Tutorial/issues/4)

2. Internal: Invoking GPU asm compilation is supported on Cuda non-Windows platforms onlyRelying on driver to perform ptx compilation. Modify $PATH to customize ptxas location.
ref: https://github.com/tensorflow/models/issues/7640

3. could not synchronize on CUDA context: CUDA_ERROR_ILLEGAL_ADDRESS: an illegal memory access was encountered :: 0x00007FFE2B93BA05	tensorflow::CurrentStackTrace. GPU sync failed
solution: restart the program. (https://stackoverflow.com/questions/51112126/gpu-sync-failed-while-using-tensorflow)
'''



