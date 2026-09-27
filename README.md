# Eagles AI Academy — Computer Vision Track

## Teaching Approach

- Begin every session with a working example and a visual overview of the complete pipeline.
- Explain each component after students understand its purpose in the pipeline.
- Connect concepts to practical code, visualizations, and experiments.
- Use PyTorch for the coding examples in Sessions 1 and 2.
- Select examples from the reference chapters rather than covering every exercise.
- Follow the sequence: demonstration → pipeline overview → component explanations → implementation → experimentation.

## Session 1 — From Machine Learning to Neural Networks

- Visual demonstration: model predictions before and after training
- The complete ML pipeline: data → splitting → model → predictions → loss → parameter updates → validation → final testing
- Brief revision of AI, machine learning, and deep learning
- Supervised vs. unsupervised learning
- Regression vs. classification
- Problem definition: inputs, targets, and evaluation metrics
- Training, validation, and test sets; avoiding data leakage
- PyTorch essentials: tensors, shapes, basic operations, and CPU/GPU devices
- Linear regression with visual examples
- Loss and cost functions
- Gradient descent, learning rate, and optimization
- Logistic regression, probabilities, and decision boundaries
- Model evaluation and interpreting predictions
- From a perceptron to multilayer neural networks
- Activation functions and the need for nonlinearity
- Forward propagation and backpropagation intuition
- Overfitting, underfitting, and learning curves
- Hands-on PyTorch training, evaluation, saving, and loading a model

## Session 2 — Intro to Computer Vision and CNNs

- Visual demonstration: image-classification predictions and images represented as pixel values
- The image-classification pipeline: images → preprocessing → model → predictions → evaluation
- Introduction to computer vision and its main tasks
- Image representation: pixels, channels, matrices, and tensor shapes
- Image resizing, normalization, and dataset preparation
- Using fully connected neural networks for images and their limitations
- Why CNNs: spatial structure and shared filters
- Convolution, filters, feature maps, stride, and padding
- Pooling and feature extraction
- Visualizing convolution and feature maps
- Image augmentation and label-preserving transformations
- PyTorch datasets and data loaders
- Loading custom image datasets and applying transforms
- Building and training a small CNN in PyTorch
- Model evaluation and analysis of incorrect predictions
- Brief visual architecture overview: VGG and ResNet
- ImageNet as a dataset used for pretraining, not a network architecture
- Transfer learning and pretrained weights
- Replacing the classification head for a custom dataset
- Feature extraction, freezing layers, and fine-tuning
- Practical comparison of a small CNN and a pretrained image classifier

## Session 3 — Introduction to OpenCV & Object Detection

- Working demonstration: pretrained YOLO inference on an image, video, and camera feed
- The detection pipeline: frames → detector → boxes, classes, and confidence scores → visualization
- Introduction to OpenCV and its role in the detection pipeline
- Reading, displaying, cropping, and resizing images
- Reading video frames and accessing a camera
- Drawing bounding boxes and labels; saving images and video
- Classification vs. object detection
- Interpreting detector outputs before exploring model internals
- Bounding boxes, image coordinates, and normalized coordinates
- Converting between bounding-box formats
- Region-based detection: R-CNN → Fast R-CNN → Faster R-CNN
- One-stage vs. two-stage detectors
- YOLO concepts and how its detection workflow works
- IoU, precision, recall, mAP, and confidence thresholds
- Visual analysis of false positives and missed targets
- Practical video inference and extraction of detections, crops, and frame timestamps

## Session 4 — Custom Model Training & UAV Target Localization

- Working demonstration: the complete UAV mission pipeline and its final outputs
- Pipeline overview: data collection → annotation → dataset preparation → custom training → detection → telemetry synchronization → target geolocation → export
- Competition requirements, inputs, outputs, and runtime constraints
- Data collection and camera settings for UAV imagery
- Annotation rules, consistent bounding boxes, and label quality
- Introduction to Roboflow for annotation and dataset management
- Dataset splitting by recording or flight to reduce leakage
- Dataset preprocessing, augmentation, and export for YOLO training
- Custom YOLO training, validation, and inference
- Evaluating the trained detector on separate recordings
- Camera-model intuition: intrinsics, lens distortion, and calibration
- Camera orientation and coordinate frames
- Pixel-to-ray conversion and ground intersection
- Ground-plane assumptions and altitude references
- GoPro telemetry and a guided extraction workflow
- Synchronizing video frames and detections with telemetry
- Combining detection and target geolocation
- Handling repeated observations and duplicate targets
- Exporting target coordinates and cropped images
- Validation against known target locations
- Error sources: timing, GPS, altitude, orientation, and calibration
- Guided integration using a short video, prepared telemetry, and a provided geolocation notebook
