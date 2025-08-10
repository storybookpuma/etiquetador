import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random
import json
from Kmeans import KMeans
from KNN import KNN
from utils_data import load_imgs
from skimage.transform import resize

# --- Retrieval by Color ---

def is_color_in_image(tags, target_colors):
    for tag in tags:
        if tag in target_colors:
            return True
    return False

def get_image_tags(image_path, n_colors=5):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: Image file {image_path} does not exist or cannot be read.")
        return []

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixels = image.reshape((-1, 3))

    kmeans = KMeans(pixels, K=n_colors)
    kmeans.fit()
    centers = kmeans.centroids

    color_names = get_colors(centers)
    print(f"Image {image_path} has colors: {color_names}")
    return color_names

def get_colors(centroids):
    color_dict = {
        'red': [(np.array([0, 50, 50]), np.array([10, 255, 255])), (np.array([170, 50, 50]), np.array([180, 255, 255]))],
        'blue': [(np.array([100, 150, 0]), np.array([140, 255, 255]))],
        'green': [(np.array([40, 50, 50]), np.array([90, 255, 255]))],
        'yellow': [(np.array([20, 100, 100]), np.array([30, 255, 255]))],
        'black': [(np.array([0, 0, 0]), np.array([180, 255, 30]))],
        'white': [(np.array([0, 0, 200]), np.array([180, 20, 255]))],
        'gray': [(np.array([0, 0, 50]), np.array([180, 20, 200]))],
        'brown': [(np.array([10, 100, 20]), np.array([20, 255, 200]))],
        'purple': [(np.array([130, 50, 50]), np.array([160, 255, 255]))],
        'pink': [(np.array([160, 50, 50]), np.array([170, 255, 255]))]
    }

    hsv_centroids = [cv2.cvtColor(np.uint8([[centroid]]), cv2.COLOR_RGB2HSV)[0][0] for centroid in centroids]

    color_labels = []
    for hsv in hsv_centroids:
        for color_name, ranges in color_dict.items():
            for lower, upper in ranges:
                if np.all(lower <= hsv) and np.all(hsv <= upper):
                    color_labels.append(color_name)
                    break

    return color_labels

def plot_images(image_paths, title):
    plt.figure(figsize=(10, 5))
    for i, image_path in enumerate(image_paths):
        img = plt.imread(image_path)
        plt.subplot(1, len(image_paths), i + 1)
        plt.imshow(img)
        plt.axis('off')
    plt.suptitle(title)
    plt.show()

def retrieval_by_color(image_paths, query_colors, n_colors=5, max_images=10, threshold_percentage=0.1):
    matches = []

    random.shuffle(image_paths)

    for path in image_paths:
        tags = get_image_tags(path, n_colors=n_colors)
        if is_color_in_image(tags, query_colors):
            matches.append(path)
        if len(matches) >= max_images:
            break

    return matches

# --- Retrieval by Shape ---

def show_images(images, titles=None, figsize=(20, 10), columns=5):
    if not images:
        print("There are no images to show.")
        return

    plt.figure(figsize=figsize)
    rows = len(images) // columns + (len(images) % columns > 0)
    for i, img in enumerate(images):
        ax = plt.subplot(rows, columns, i + 1)
        ax.imshow(img)
        ax.set_title(titles[i] if titles else f"Image {i+1}")
        ax.axis('off')
    plt.tight_layout()
    plt.show()

def load_and_normalize_imgs(img_paths, target_height, target_width):
    imgs = load_imgs(img_paths, target_height, target_width, with_color=True)
    imgs = [img / 255.0 for img in imgs]  
    return imgs

def Retrieval_by_shape_knn(images, knn, query_shape, k=5, threshold_percentage=0.1, max_images=10):
    test_data = np.array([resize(img, (80, 60, 3)).flatten() for img in images])
    knn.get_k_neighbours(test_data, k)
    predicted_labels = knn.get_class()

    matched_images = []
    for i, (image, label) in enumerate(zip(images, predicted_labels)):
        if label == query_shape:
            matching_percentage = knn.neighbors[i].tolist().count(query_shape) / k
            if matching_percentage >= threshold_percentage:
                matched_images.append((image, matching_percentage))

    matched_images.sort(key=lambda x: x[1], reverse=True)
    
    if len(matched_images) > max_images:
        matched_images = random.sample(matched_images, max_images)
    
    return [img for img, _ in matched_images]

# --- Main ---

train_image_paths = [os.path.join('./images/train', img) for img in os.listdir('./images/train')]
test_image_paths = [os.path.join('./images/test', img) for img in os.listdir('./images/test')]

# --- Example usage of Retrieval by Color ---
color_query = 'red'  
color_names = [color_query]
train_color_matches = retrieval_by_color(train_image_paths, color_names)
test_color_matches = retrieval_by_color(test_image_paths, color_names)

plot_images(train_color_matches, f'Train Images with {color_query.capitalize()} Color')
plot_images(test_color_matches, f'Test Images with {color_query.capitalize()} Color')

# --- Example usage of Retrieval by Shape ---

with open('./images/gt_reduced.json', 'r') as f:
    ground_truth = json.load(f)

train_img_names = list(ground_truth.keys())
class_labels = [ground_truth[name][0] for name in train_img_names]  

train_img_paths = [os.path.join('./images/train', name + '.jpg') for name in train_img_names]

existing_img_paths = [path for path in train_img_paths if os.path.exists(path)]

if not existing_img_paths:
    print("No images were found on the specified routes.")
else:
    train_imgs = load_and_normalize_imgs(existing_img_paths, 256, 256)

    X = np.array([resize(img, (80, 60, 3)).flatten() for img in train_imgs])

    if X.size == 0:
        print("Error: The images could not be loaded correctly.")
    else:
        knn = KNN(train_data=X, labels=class_labels)

        query_shape = 'Shirts'  
        print("Shape Query Result:")
        shape_result = Retrieval_by_shape_knn(train_imgs, knn, query_shape, k=5, threshold_percentage=0.1, max_images=10)
        show_images(shape_result, titles=['Shape Match' for _ in shape_result])
